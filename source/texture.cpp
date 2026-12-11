#include "texture.hpp"

#include <cstring>
#include <iostream>

#include "graphics_internal.hpp"

#define STB_IMAGE_IMPLEMENTATION
#include <stb_image.h>

namespace graphics {

namespace {

// Одноразовый командный буфер для transition/copy.
struct OneShot {
    VkCommandPool pool = VK_NULL_HANDLE;
    VkCommandBuffer cb  = VK_NULL_HANDLE;
};

OneShot beginOneShot() {
    OneShot o;
    VkCommandPoolCreateInfo poolInfo = {
        .sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO,
        .flags = VK_COMMAND_POOL_CREATE_TRANSIENT_BIT,
        .queueFamilyIndex = internal::getGraphicsQueueIndex(),
    };
    vkCreateCommandPool(internal::getDevice(), &poolInfo, nullptr, &o.pool);

    VkCommandBufferAllocateInfo cbInfo = {
        .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
        .commandPool = o.pool,
        .level = VK_COMMAND_BUFFER_LEVEL_PRIMARY,
        .commandBufferCount = 1,
    };
    vkAllocateCommandBuffers(internal::getDevice(), &cbInfo, &o.cb);

    VkCommandBufferBeginInfo beginInfo = {
        .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
        .flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT,
    };
    vkBeginCommandBuffer(o.cb, &beginInfo);
    return o;
}

void endOneShot(OneShot& o) {
    vkEndCommandBuffer(o.cb);
    VkSubmitInfo submit = {
        .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO,
        .commandBufferCount = 1,
        .pCommandBuffers = &o.cb,
    };
    vkQueueSubmit(internal::getGraphicsQueue(), 1, &submit, VK_NULL_HANDLE);
    vkQueueWaitIdle(internal::getGraphicsQueue());
    vkDestroyCommandPool(internal::getDevice(), o.pool, nullptr);
}

void imageBarrier(VkCommandBuffer cb, VkImage image,
                  VkImageLayout oldLayout, VkImageLayout newLayout,
                  VkAccessFlags srcAccess, VkAccessFlags dstAccess,
                  VkPipelineStageFlags srcStage, VkPipelineStageFlags dstStage) {
    VkImageMemoryBarrier barrier = {
        .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER,
        .srcAccessMask = srcAccess,
        .dstAccessMask = dstAccess,
        .oldLayout = oldLayout,
        .newLayout = newLayout,
        .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
        .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
        .image = image,
        .subresourceRange = {
            .aspectMask = VK_IMAGE_ASPECT_COLOR_BIT,
            .baseMipLevel = 0, .levelCount = 1,
            .baseArrayLayer = 0, .layerCount = 1,
        },
    };
    vkCmdPipelineBarrier(cb, srcStage, dstStage, 0, 0, nullptr, 0, nullptr, 1, &barrier);
}

} // namespace

Texture loadTexture(const std::string& path, const std::string& debugName) {
    Texture tex;
    tex.name = debugName;

    int w = 0, h = 0, channels = 0;
    stbi_set_flip_vertically_on_load(true);
    stbi_uc* pixels = stbi_load(path.c_str(), &w, &h, &channels, STBI_rgb_alpha);
    if (!pixels) {
        std::cerr << "Failed to load texture: " << path << '\n';
        return tex;  // ничего не выделено — утечки нет
    }
    tex.width = w;
    tex.height = h;
    const VkDeviceSize imageSize = VkDeviceSize(w) * h * 4;

    // --- Staging ---
    auto staging = internal::createBuffer(
        imageSize,
        VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
        VMA_MEMORY_USAGE_AUTO,
        VMA_ALLOCATION_CREATE_HOST_ACCESS_SEQUENTIAL_WRITE_BIT |
            VMA_ALLOCATION_CREATE_MAPPED_BIT);

    if (staging.buffer == VK_NULL_HANDLE) {
        stbi_image_free(pixels);
        return tex;  // утечки нет: staging не создан
    }

    void* mapped = nullptr;
    vmaMapMemory(internal::getAllocator(), staging.allocation, &mapped);
    std::memcpy(mapped, pixels, static_cast<size_t>(imageSize));
    vmaUnmapMemory(internal::getAllocator(), staging.allocation);
    stbi_image_free(pixels);

    // --- VkImage ---
    VkImageCreateInfo imgInfo = {
        .sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO,
        .imageType = VK_IMAGE_TYPE_2D,
        .format = VK_FORMAT_R8G8B8A8_SRGB,
        .extent = { uint32_t(w), uint32_t(h), 1 },
        .mipLevels = 1,
        .arrayLayers = 1,
        .samples = VK_SAMPLE_COUNT_1_BIT,
        .tiling = VK_IMAGE_TILING_OPTIMAL,
        .usage = VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_SAMPLED_BIT,
        .sharingMode = VK_SHARING_MODE_EXCLUSIVE,
        .initialLayout = VK_IMAGE_LAYOUT_UNDEFINED,
    };
    VmaAllocationCreateInfo allocInfo = {
        .usage = VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE,
    };
    if (vmaCreateImage(internal::getAllocator(), &imgInfo, &allocInfo,
                       &tex.image, &tex.allocation, nullptr) != VK_SUCCESS) {
        std::cerr << "Failed to create VkImage\n";
        internal::destroyBuffer(staging);
        return tex;  // VkImage не создан, staging освобожден
    }

    // --- Копирование через one-shot ---
    {
        OneShot o = beginOneShot();
        imageBarrier(o.cb, tex.image,
                     VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                     0, VK_ACCESS_TRANSFER_WRITE_BIT,
                     VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT);

        VkBufferImageCopy region = {
            .bufferOffset = 0,
            .bufferRowLength = 0,
            .bufferImageHeight = 0,
            .imageSubresource = {
                .aspectMask = VK_IMAGE_ASPECT_COLOR_BIT,
                .mipLevel = 0, .baseArrayLayer = 0, .layerCount = 1,
            },
            .imageOffset = {0, 0, 0},
            .imageExtent = { uint32_t(w), uint32_t(h), 1 },
        };
        vkCmdCopyBufferToImage(o.cb, staging.buffer, tex.image,
                               VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &region);

        imageBarrier(o.cb, tex.image,
                     VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                     VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                     VK_ACCESS_TRANSFER_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT,
                     VK_PIPELINE_STAGE_TRANSFER_BIT,
                     VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT);
        endOneShot(o);
    }

    internal::destroyBuffer(staging);

    // --- ImageView ---
    VkImageViewCreateInfo viewInfo = {
        .sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO,
        .image = tex.image,
        .viewType = VK_IMAGE_VIEW_TYPE_2D,
        .format = VK_FORMAT_R8G8B8A8_SRGB,
        .subresourceRange = {
            .aspectMask = VK_IMAGE_ASPECT_COLOR_BIT,
            .baseMipLevel = 0, .levelCount = 1,
            .baseArrayLayer = 0, .layerCount = 1,
        },
    };
    if (vkCreateImageView(internal::getDevice(), &viewInfo, nullptr, &tex.view) != VK_SUCCESS) {
        std::cerr << "Failed to create ImageView\n";
        vmaDestroyImage(internal::getAllocator(), tex.image, tex.allocation);
        tex.image = VK_NULL_HANDLE;
        tex.allocation = VK_NULL_HANDLE;
        return tex;  // VkImage освобождена
    }

    // --- Sampler ---
    VkPhysicalDeviceProperties props{};
    vkGetPhysicalDeviceProperties(internal::context.physical_device, &props);

    VkSamplerCreateInfo samplerInfo = {
        .sType = VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO,
        .magFilter = VK_FILTER_LINEAR,
        .minFilter = VK_FILTER_LINEAR,
        .mipmapMode = VK_SAMPLER_MIPMAP_MODE_LINEAR,
        .addressModeU = VK_SAMPLER_ADDRESS_MODE_REPEAT,
        .addressModeV = VK_SAMPLER_ADDRESS_MODE_REPEAT,
        .addressModeW = VK_SAMPLER_ADDRESS_MODE_REPEAT,
        .anisotropyEnable = VK_TRUE,
        .maxAnisotropy = props.limits.maxSamplerAnisotropy,
        .compareEnable = VK_FALSE,
        .borderColor = VK_BORDER_COLOR_INT_OPAQUE_BLACK,
        .unnormalizedCoordinates = VK_FALSE,
    };
    if (vkCreateSampler(internal::getDevice(), &samplerInfo, nullptr, &tex.sampler) != VK_SUCCESS) {
        std::cerr << "Failed to create Sampler\n";
        vkDestroyImageView(internal::getDevice(), tex.view, nullptr);
        tex.view = VK_NULL_HANDLE;
        vmaDestroyImage(internal::getAllocator(), tex.image, tex.allocation);
        tex.image = VK_NULL_HANDLE;
        tex.allocation = VK_NULL_HANDLE;
        return tex;  // всё предыдущее освобождено
    }

    return tex;
}

void destroyTexture(Texture& tex) {
    VkDevice dev = internal::getDevice();
    if (tex.sampler != VK_NULL_HANDLE) vkDestroySampler(dev, tex.sampler, nullptr);
    if (tex.view != VK_NULL_HANDLE)    vkDestroyImageView(dev, tex.view, nullptr);
    if (tex.image != VK_NULL_HANDLE)
        vmaDestroyImage(internal::getAllocator(), tex.image, tex.allocation);
    tex = {};
}

} // namespace graphics