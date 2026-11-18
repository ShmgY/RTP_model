#include <algorithm>
#include <cstddef>
#include <vector>

// The input drive and Gaussian noise are time-major [time, batch, class].
// Spikes reset the membrane in the same step as the PyTorch reference.
extern "C" void dm_lif_counts(
    const float* drive, const float* noise, int time_steps, int batch_size,
    int classes, float decay, float threshold, float noise_std, float* counts
) {
    const std::size_t width = static_cast<std::size_t>(batch_size) * classes;
    std::vector<float> membrane(width, 0.0f);
    for (int time = 0; time < time_steps; ++time) {
        const std::size_t offset = static_cast<std::size_t>(time) * width;
        for (std::size_t index = 0; index < width; ++index) {
            float voltage = decay * membrane[index] + drive[offset + index]
                            + noise_std * noise[offset + index];
            if (voltage > threshold) {
                counts[index] += 1.0f;
                voltage = 0.0f;
            }
            membrane[index] = std::max(voltage, 0.0f);
        }
    }
}
