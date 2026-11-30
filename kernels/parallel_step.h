#pragma once

#include <omp.h>

#include <algorithm>
#include <cmath>
#include <optional>
#include <stdexcept>
#include <utility>

// Included by pressure_cpu.cpp after the velocity kernels.
namespace {

template <Kernel Mode, bool Track>
ProjectionStats FluidStepper::run_parallel_step(Velocity velocity, double* pressure, double dt,
                                               double u_inf, double nu, double gain, int limit,
                                               double tol, double omega, int threads, int tile_rows, Schedule mode,
                                               RecordingStep recording) {
    const auto advected = velocity_a_.fields(size_);
    const auto spare = velocity_b_.fields(size_);
    const int tile_count = 1 + (height_ - 1) / tile_rows;
    const bool pinned = mode != Schedule::dynamic;
    const bool static_rows = mode == Schedule::equal_static || mode == Schedule::weighted;
    schedule_.mode = mode;
    if (pinned && int(schedule_.workers.size()) != threads) {
        schedule_.workers = select_cpus(threads);
        schedule_.calibration_samples = 0;
    }
    int items = tile_count;
    bool calibration = false;
    bool calibration_warmup = false;
    tile_stats_.resize(static_rows ? threads : tile_count);
    const auto bounds = [&](int tile) {
        if (static_rows) {
            const auto& w = schedule_.workers[tile];
            return std::pair<int, int>{w.first, w.last};
        }
        const int first = tile * tile_rows;
        return std::pair<int, int>{first, first + std::min(tile_rows, height_ - first)};
    };
    const int diffusion_iterations = std::max(4, limit / 4);
    const double a = nu * dt;
    const double inverse = 1.0 / (1.0 + 4.0 * a);
    enum class Failure { none, affinity, advection, confinement };
    Failure failure = Failure::none;
    bool apply_force = false;
    double force_scale = 0.0;
    int completed = limit;
    int team_size = 1;
    std::optional<double> residual;
    if (!pinned) clear_solid(velocity);

    // A single team stays alive through every stage and both Jacobi solvers.
    // The implicit worksharing barrier is the dependency between time levels.
    #pragma omp parallel num_threads(threads)
    {
        const int worker = omp_get_thread_num();
        ScopedCpuAffinity affinity(pinned ? schedule_.workers[worker].cpu : -1);
        if (pinned) {
            auto& profile = schedule_.workers[worker];
            profile.attached = affinity.is_on(profile.cpu);
            #pragma omp barrier
            #pragma omp single
            {
                team_size = omp_get_num_threads();
                if (mode == Schedule::weighted) {
                    if (schedule_.calibrated_team != team_size || schedule_.calibration_kernel != Mode ||
                        schedule_.calibration_iterations != limit) {
                        schedule_.calibration_samples = 0;
                        schedule_.calibrated_team = team_size;
                        schedule_.calibration_kernel = Mode;
                        schedule_.calibration_iterations = limit;
                    }
                    calibration_warmup = schedule_.calibration_samples == 0;
                    calibration = schedule_.calibration_samples == 1;
                }
                for (int i = 0; i < team_size; ++i) {
                    if (!schedule_.workers[i].attached) failure = Failure::affinity;
                }
                if (static_rows) {
                    items = team_size;
                    schedule_.assign_rows(height_, team_size,
                                          mode == Schedule::weighted && schedule_.calibration_samples == 2);
                }
                if (failure == Failure::none) clear_solid(velocity);
            }
        } else {
            #pragma omp single nowait
            { team_size = omp_get_num_threads(); }
        }
        double measured_ms = 0;
        const auto tiles = [&](auto operation) {
            workshare(static_rows, items, worker, calibration, measured_ms, operation);
        };

        if (failure == Failure::none) {
            tiles([&](int tile) {
                const auto [first, last] = bounds(tile);
                tile_stats_[tile].invalid_advection = !advect_velocity<Mode != Kernel::scalar>(velocity, advected, dt, first, last);
            });
            #pragma omp single
            {
                for (int i = 0; i < items; ++i) {
                    if (tile_stats_[i].invalid_advection) failure = Failure::advection;
                }
            }
        }

        if (failure == Failure::none) {
            if (nu > 0.0) {
                // Derive both buffers from parity in each worker. Only one barrier per sweep.
                for (int iteration = 0; iteration < diffusion_iterations; ++iteration) {
                    const bool write_final = (diffusion_iterations - iteration) % 2 != 0;
                    const auto output = write_final ? velocity : spare;
                    const auto input = iteration == 0 ? advected : (write_final ? spare : velocity);
                    tiles([&](int tile) {
                        const auto [first, last] = bounds(tile);
                        diffusion_sweep<Mode != Kernel::scalar>(input, advected, output, a, inverse, first, last);
                    });
                }
            } else {
                tiles([&](int tile) {
                    const auto [first, last] = bounds(tile);
                    const auto offset = row(first), length = row(last) - offset;
                    std::copy_n(advected.u + offset, length, velocity.u + offset);
                    std::copy_n(advected.v + offset, length, velocity.v + offset);
                });
            }

            if (gain > 0.0) {
                tiles([&](int tile) {
                    const auto [first, last] = bounds(tile);
                    compute_vorticity<Mode != Kernel::scalar>(velocity, advected.u, first, last);
                });
                tiles([&](int tile) {
                    const auto [first, last] = bounds(tile);
                    tile_stats_[tile].peak = confinement_force<Mode != Kernel::scalar>(advected.u, spare, first, last);
                });
                #pragma omp single
                {
                    double peak = 0.0;
                    for (int i = 0; i < items; ++i) {
                        const auto& stats = tile_stats_[i];
                        if (std::isnan(stats.peak)) failure = Failure::confinement;
                        peak = std::max(peak, stats.peak);
                    }
                    apply_force = failure == Failure::none && peak > 1e-12;
                    if (apply_force) force_scale = (gain * u_inf) / peak;
                }
                if (apply_force) {
                    tiles([&](int tile) {
                        const auto [first, last] = bounds(tile);
                        add_force<Mode != Kernel::scalar>(velocity, spare, force_scale, row(first), row(last));
                    });
                }
            }
        }

        if (failure == Failure::none) {
            #pragma omp single
            {
                if (apply_force) clear_solid(velocity);
                apply_velocity_boundary(velocity, u_inf);
            }
            tiles([&](int tile) {
                const auto [first, last] = bounds(tile);
                tile_stats_[tile].div_before = divergence_sum<Mode, true>(velocity.u, velocity.v, first, last);
            });

            for (int iteration = 0; iteration < limit; ++iteration) {
                auto* source = iteration % 2 ? scratch_.data() : pressure;
                auto* dest = iteration % 2 ? pressure : scratch_.data();
                tiles([&](int tile) {
                    const auto [first, last] = bounds(tile);
                    Residual error;
                    sweep<Mode, Track>(source, dest, omega, error, first, last);
                    if constexpr (Track) tile_stats_[tile].residual = error.value();
                });
                if constexpr (Track) {
                    #pragma omp single
                    {
                        double maximum = 0.0;
                        for (int i = 0; i < items; ++i) maximum = std::max(maximum, tile_stats_[i].residual);
                        if (iteration > 0 && maximum <= tol) {
                            completed = iteration;
                            residual = maximum;
                        }
                    }
                    if (residual) break;
                }
            }

            const auto* final_pressure = completed % 2 ? scratch_.data() : pressure;
            tiles([&](int tile) {
                const auto [first, last] = bounds(tile);
                if constexpr (Track) {
                    if (!residual) tile_stats_[tile].residual = final_residual(final_pressure, first, last);
                }
                if (final_pressure != pressure) {
                    const auto offset = row(first);
                    std::copy_n(final_pressure + offset, row(last) - offset, pressure + offset);
                }
                subtract_gradient<Mode>(velocity.u, velocity.v, final_pressure, first, last);
            });
            workshare<true>(static_rows, items, worker, calibration, measured_ms, [&](int tile) {
                const auto [first, last] = bounds(tile);
                auto& stats = tile_stats_[tile];
                stats.div_after = divergence_sum<Mode, false>(velocity.u, velocity.v, first, last);
                stats.invalid_velocity = !finite_velocity<Mode != Kernel::scalar>(velocity, row(first), row(last));
                if (recording.frame.output && !stats.invalid_velocity) {
                    capture_vorticity<Mode != Kernel::scalar>(velocity, advected.u, recording.frame, first, last);
                }
            });
            if (recording.recorder) {
                recording.recorder->advance_range(velocity.u, velocity.v, solid_.data(), recording.tick,
                                                  worker, omp_get_num_threads());
            }
        }
        if (calibration) schedule_.workers[worker].equal_ms = measured_ms;
    }

    if (failure == Failure::affinity) throw std::runtime_error("could not bind OpenMP workers to their assigned CPUs");
    if (failure == Failure::advection) throw std::runtime_error("non-finite backtracing coordinate in C++ advection");
    if (failure == Failure::confinement) throw std::runtime_error("non-finite vorticity confinement force in C++ step");
    double before = 0.0, after = 0.0, maximum = 0.0;
    for (int i = 0; i < items; ++i) {
        const auto& stats = tile_stats_[i];
        if (stats.invalid_velocity) throw std::runtime_error("non-finite velocity after C++ step");
        before += stats.div_before;
        after += stats.div_after;
        if constexpr (Track) maximum = std::max(maximum, stats.residual);
    }
    schedule_.active_team = team_size;
    if (calibration_warmup) schedule_.calibration_samples = 1;
    if (calibration) schedule_.calibrate(team_size, height_);
    std::optional<bool> converged;
    if constexpr (Track) {
        if (!residual) residual = maximum;
        converged = *residual <= tol;
    }
    return {completed, residual, converged, rms_divergence(before), rms_divergence(after), team_size};
}

template <Kernel Mode>
ProjectionStats FluidStepper::step_with_kernel(Velocity velocity, double* pressure, double dt, double u_inf,
                                              double nu, double gain, int limit, std::optional<double> tolerance,
                                              double omega, int threads, int tile_rows, Schedule mode,
                                              RecordingStep recording) {
    if (threads == 1 && mode == Schedule::dynamic) {
        schedule_.mode = mode;
        return run_step<Mode>(velocity, pressure, dt, u_inf, nu, gain, limit, tolerance, omega, recording);
    }
    if (tolerance) {
        return run_parallel_step<Mode, true>(velocity, pressure, dt, u_inf, nu, gain, limit,
                                             *tolerance, omega, threads, tile_rows, mode, recording);
    }
    return run_parallel_step<Mode, false>(velocity, pressure, dt, u_inf, nu, gain, limit,
                                          0.0, omega, threads, tile_rows, mode, recording);
}

}  // namespace
