#pragma once

#include <cstdint>
#include <string>
#include <vector>

#include <vulkan/vulkan_core.h>

#include <vk_mem_alloc.h>

struct GLFWwindow;

namespace graphics::internal {

struct Context {
    VkPhysicalDevice physical_device;
    VkDevice device;

    VmaAllocator allocator;

    VkQueue graphics_queue;
    uint32_t graphics_queue_index;

    VkFormat swapchain_format;
    VkExtent2D swapchain_extent;

    VkRenderPass render_pass;
};

struct FrameData {
    VkFramebuffer framebuffer;
    VkCommandBuffer command_buffer;
};

// VkBuffer + VmaAllocation в одном объекте.
// Удобно возвращать из createBuffer и использовать в application.
struct Buffer {
    VkBuffer buffer = VK_NULL_HANDLE;
    VmaAllocation allocation = VK_NULL_HANDLE;
    VkDeviceSize size = 0;
};

extern Context context;

bool initialize(GLFWwindow* const window);
void shutdown();

void resize(uint32_t width, uint32_t height);

FrameData prepare();
void submitAndPresent();

// ---------------------------------------------------------------------------
// Утилиты, которыми пользуется application.
// ---------------------------------------------------------------------------

// Создаёт буфер с заданным размером и usage. Память выделяется через VMA.
// Для uniform-буферов используйте VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT с
// memoryUsage = VMA_MEMORY_USAGE_AUTO и flags = VMA_ALLOCATION_CREATE_HOST_ACCESS_SEQUENTIAL_WRITE_BIT.
// Для вершин/индексов — VK_BUFFER_USAGE_TRANSFER_DST_BIT с
// memoryUsage = VMA_MEMORY_USAGE_AUTO и последующей загрузкой через uploadToBuffer.
Buffer createBuffer(VkDeviceSize size, VkBufferUsageFlags usage,
                    VmaMemoryUsage memoryUsage, VmaAllocationCreateFlags flags);

// Уничтожает буфер и освобождает память.
void destroyBuffer(Buffer& buffer);

// Копирует данные из CPU в буфер. Для device-local буферов делает это
// через staging-буфер и одноразовый командный буфер.
void uploadToBuffer(const Buffer& buffer, const void* data, VkDeviceSize size);

// Читает .spv-файл и создаёт из него VkShaderModule.
// Возвращает VK_NULL_HANDLE при ошибке.
VkShaderModule loadShaderModule(const std::string& path);

// Обновляет содержимое host-visible буфера (например, uniform-буфера).
// Если буфер не host-visible — ничего не делает и пишет в stderr.
void updateUniformBuffer(const Buffer& buffer, const void* data, VkDeviceSize size);

// Геттеры — чтобы application не лазил напрямую в context.
VkDevice getDevice();
VmaAllocator getAllocator();
VkRenderPass getRenderPass();
VkExtent2D getSwapchainExtent();
VkQueue getGraphicsQueue();
uint32_t getGraphicsQueueIndex();

// Вспомогательная функция: возвращает абсолютный путь до папки shaders,
// определённой в CMake как SHADERS_DIR. Если её нет — вернёт "shaders".
std::string getShadersDir();

} // namespace graphics::internal