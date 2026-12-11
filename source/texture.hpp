#pragma once

#include <string>
#include <vulkan/vulkan_core.h>
#include <vk_mem_alloc.h>

namespace graphics {

struct Texture {
    VkImage image = VK_NULL_HANDLE;
    VmaAllocation allocation = VK_NULL_HANDLE;
    VkImageView view = VK_NULL_HANDLE;
    VkSampler sampler = VK_NULL_HANDLE;
    int width = 0;
    int height = 0;
    std::string name;
};

// Загружает изображение с диска (stb_image), создаёт VkImage в VRAM
// через staging, делает transition в SHADER_READ_ONLY_OPTIMAL.
// Создаёт sampler с трилинейной фильтрацией + анизотропией.
Texture loadTexture(const std::string& path, const std::string& debugName);

void destroyTexture(Texture& tex);

} // namespace graphics