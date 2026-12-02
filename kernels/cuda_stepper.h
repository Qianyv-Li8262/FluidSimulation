#pragma once

#include <cstdint>
#include <memory>
#include <utility>

struct CudaStencilOptions {
    int diffusion_chebyshev = 0;
    bool diffusion_soa = false;
    bool diffusion_cluster = false;
};

class CudaStepper {
public:
    CudaStepper(int nx, int ny, const bool* solid, float dt, float u_inf, float nu,
                float gain, int iterations, float omega, int pressure_halo, int pressure_tile_rows,
                int diffusion_halo = 5, int diffusion_tile_rows = 24, CudaStencilOptions stencil = {});
    ~CudaStepper();

    int width() const;
    int height() const;
    void step();
    void synchronize() const;
    void snapshot(float* velocity, float* pressure) const;
    std::pair<float, float> divergence() const;
    void midpoint_velocities(const float* points, float* velocities, int count);
    void vorticity_frame(float* frame, int sub);
    float probe(int x, int y) const;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};
