#include "application.hpp"

#include <imgui.h>

#include <cstring>
#include <iostream>
#include <vector>

#include "cone.hpp"
#include "math.hpp"
#include "texture.hpp"

namespace application {

namespace {

struct AppState {
    float cameraYaw = 30.0f;
    float cameraPitch = 20.0f;
    float cameraDistance = 4.0f;
    float cameraFov = 60.0f;

    math::Vec3 lightDirection = { -0.3f, -1.0f, -0.5f };
    math::Vec3 lightColor = { 1.0f, 1.0f, 1.0f };
    float lightIntensity = 1.0f;

    math::Vec3 ambientColor = { 1.0f, 1.0f, 1.0f };
    float ambientIntensity = 0.1f;

    float objectYaw = 0.0f;
    float objectPitch = 0.0f;
    float objectScale = 1.0f;
    math::Vec3 materialTint = { 1.0f, 1.0f, 1.0f };
    math::Vec3 specularColor = { 1.0f, 1.0f, 1.0f };
    float shininess = 32.0f;

    int selectedTexture = 0;
    bool useNonTrivial = false;
    float lodBias = 0.0f;

    // Shadow
    float shadowOrthoArea   = 6.0f;
    float depthBiasConstant = 1.25f;
    float depthBiasSlope    = 1.75f;
    float shadowReceiverBias = 0.0015f;
};

AppState state;

struct CameraUBO {
    math::Mat4 view;
    math::Mat4 proj;
    math::Mat4 lightSpaceMatrix;
    math::Vec3 cameraPos;      float _c0;
    math::Vec3 lightDirection; float _c1;
    math::Vec3 lightColor;     float _c2;
    math::Vec3 ambientColor;   float _c3;
    math::Vec4 shadowParams;
};

constexpr VkDeviceSize kModelPropsStride = 256;

struct ModelProps {
    math::Mat4 model;
    math::Vec3 materialAlbedo;
    float materialShininess;
    math::Vec3 specularColor;
    float _p0;
    int32_t textureIndex;
    int32_t _p1[3];
    char _padding[kModelPropsStride - 112];
};
static_assert(sizeof(ModelProps) == kModelPropsStride, "ModelProps must be 256 bytes");

struct PushConstants {
    int32_t sampleMode;
    float   lodBias;
};

struct SceneResources {
    geometry::Mesh mesh;
    graphics::internal::Buffer vertexBuffer;
    graphics::internal::Buffer indexBuffer;
    uint32_t indexCount = 0;

    geometry::Mesh floorMesh;
    graphics::internal::Buffer floorVertexBuffer;
    graphics::internal::Buffer floorIndexBuffer;
    uint32_t floorIndexCount = 0;

    graphics::internal::Buffer cameraUBO;
    graphics::internal::Buffer modelPropsUBO;

    std::vector<graphics::Texture> textures;

    VkDescriptorSetLayout descriptorSetLayout = VK_NULL_HANDLE;
    VkDescriptorPool descriptorPool = VK_NULL_HANDLE;
    VkDescriptorSet descriptorSet = VK_NULL_HANDLE;

    VkPipelineLayout pipelineLayout = VK_NULL_HANDLE;
    VkPipeline pipeline = VK_NULL_HANDLE;

    // Shadow
    VkImage shadowImage = VK_NULL_HANDLE;
    VmaAllocation shadowAllocation = VK_NULL_HANDLE;
    VkImageView shadowView = VK_NULL_HANDLE;
    VkSampler shadowSampler = VK_NULL_HANDLE;
    uint32_t shadowSize = 2048;
    bool shadowMapHasBeenRendered = false;

    VkPipeline shadowPipeline = VK_NULL_HANDLE;
    VkPipelineLayout shadowPipelineLayout = VK_NULL_HANDLE;
};

SceneResources scene;

bool createPipeline() {
    using namespace graphics::internal;

    const std::string shadersDir = getShadersDir();
    VkShaderModule vertModule = loadShaderModule(shadersDir + "/cone.vert.spv");
    VkShaderModule fragModule = loadShaderModule(shadersDir + "/cone.frag.spv");
    if (vertModule == VK_NULL_HANDLE || fragModule == VK_NULL_HANDLE) {
        std::cerr << "Failed to load shaders\n";
        return false;
    }

    const VkPipelineShaderStageCreateInfo shaderStages[] = {
        { .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
          .stage = VK_SHADER_STAGE_VERTEX_BIT,   .module = vertModule, .pName = "main" },
        { .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
          .stage = VK_SHADER_STAGE_FRAGMENT_BIT, .module = fragModule, .pName = "main" },
    };

    const VkVertexInputBindingDescription binding = {
        .binding = 0,
        .stride = sizeof(geometry::Vertex),
        .inputRate = VK_VERTEX_INPUT_RATE_VERTEX,
    };

    const VkVertexInputAttributeDescription attributes[] = {
        { .location = 0, .binding = 0, .format = VK_FORMAT_R32G32B32_SFLOAT,
          .offset = offsetof(geometry::Vertex, position) },
        { .location = 1, .binding = 0, .format = VK_FORMAT_R32G32B32_SFLOAT,
          .offset = offsetof(geometry::Vertex, normal) },
        { .location = 2, .binding = 0, .format = VK_FORMAT_R32G32_SFLOAT,
          .offset = offsetof(geometry::Vertex, uv) },
    };

    const VkPipelineVertexInputStateCreateInfo vertexInput = {
        .sType = VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO,
        .vertexBindingDescriptionCount = 1,
        .pVertexBindingDescriptions = &binding,
        .vertexAttributeDescriptionCount = 3,
        .pVertexAttributeDescriptions = attributes,
    };

    const VkPipelineInputAssemblyStateCreateInfo inputAssembly = {
        .sType = VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO,
        .topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST,
    };

    const VkPipelineViewportStateCreateInfo viewportState = {
        .sType = VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO,
        .viewportCount = 1, .scissorCount = 1,
    };

    const VkPipelineRasterizationStateCreateInfo rasterizer = {
        .sType = VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO,
        .polygonMode = VK_POLYGON_MODE_FILL,
        .cullMode = VK_CULL_MODE_BACK_BIT,
        .frontFace = VK_FRONT_FACE_COUNTER_CLOCKWISE,
        .lineWidth = 1.0f,
    };

    const VkPipelineMultisampleStateCreateInfo multisample = {
        .sType = VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO,
        .rasterizationSamples = VK_SAMPLE_COUNT_1_BIT,
    };

    const VkPipelineDepthStencilStateCreateInfo depthStencil = {
        .sType = VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO,
        .depthTestEnable = VK_TRUE,
        .depthWriteEnable = VK_TRUE,
        .depthCompareOp = VK_COMPARE_OP_LESS_OR_EQUAL,
    };

    const VkPipelineColorBlendAttachmentState colorAttachment = {
        .blendEnable = VK_FALSE,
        .colorWriteMask = VK_COLOR_COMPONENT_R_BIT | VK_COLOR_COMPONENT_G_BIT |
                          VK_COLOR_COMPONENT_B_BIT | VK_COLOR_COMPONENT_A_BIT,
    };

    const VkPipelineColorBlendStateCreateInfo colorBlend = {
        .sType = VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO,
        .attachmentCount = 1, .pAttachments = &colorAttachment,
    };

    const VkDynamicState dynamicStates[] = {
        VK_DYNAMIC_STATE_VIEWPORT, VK_DYNAMIC_STATE_SCISSOR,
    };
    const VkPipelineDynamicStateCreateInfo dynamicState = {
        .sType = VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO,
        .dynamicStateCount = 2, .pDynamicStates = dynamicStates,
    };

    const VkPushConstantRange pcRange = {
        .stageFlags = VK_SHADER_STAGE_FRAGMENT_BIT,
        .offset = 0,
        .size = sizeof(PushConstants),
    };

    const VkPipelineLayoutCreateInfo pipelineLayout = {
        .sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
        .setLayoutCount = 1,
        .pSetLayouts = &scene.descriptorSetLayout,
        .pushConstantRangeCount = 1,
        .pPushConstantRanges = &pcRange,
    };
    if (vkCreatePipelineLayout(getDevice(), &pipelineLayout, nullptr,
                               &scene.pipelineLayout) != VK_SUCCESS) {
        return false;
    }

    const VkGraphicsPipelineCreateInfo pipelineInfo = {
        .sType = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO,
        .stageCount = 2, .pStages = shaderStages,
        .pVertexInputState = &vertexInput,
        .pInputAssemblyState = &inputAssembly,
        .pViewportState = &viewportState,
        .pRasterizationState = &rasterizer,
        .pMultisampleState = &multisample,
        .pDepthStencilState = &depthStencil,
        .pColorBlendState = &colorBlend,
        .pDynamicState = &dynamicState,
        .layout = scene.pipelineLayout,
        .renderPass = getRenderPass(),
        .subpass = 0,
    };

    if (vkCreateGraphicsPipelines(getDevice(), VK_NULL_HANDLE, 1, &pipelineInfo,
                                  nullptr, &scene.pipeline) != VK_SUCCESS) {
        return false;
    }

    vkDestroyShaderModule(getDevice(), vertModule, nullptr);
    vkDestroyShaderModule(getDevice(), fragModule, nullptr);
    return true;
}

bool createShadowMap() {
    using namespace graphics::internal;
    const uint32_t size = scene.shadowSize;

    VkFormatProperties shadowFormatProperties{};
    vkGetPhysicalDeviceFormatProperties(context.physical_device,
                                        VK_FORMAT_D32_SFLOAT,
                                        &shadowFormatProperties);
    const VkFormatFeatureFlags requiredShadowFeatures =
        VK_FORMAT_FEATURE_DEPTH_STENCIL_ATTACHMENT_BIT |
        VK_FORMAT_FEATURE_SAMPLED_IMAGE_BIT;
    if ((shadowFormatProperties.optimalTilingFeatures & requiredShadowFeatures) !=
        requiredShadowFeatures) {
        std::cerr << "VK_FORMAT_D32_SFLOAT does not support depth attachment + sampling\n";
        return false;
    }

    VkImageCreateInfo imgInfo = {
        .sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO,
        .imageType = VK_IMAGE_TYPE_2D,
        .format = VK_FORMAT_D32_SFLOAT,
        .extent = { size, size, 1 },
        .mipLevels = 1,
        .arrayLayers = 1,
        .samples = VK_SAMPLE_COUNT_1_BIT,
        .tiling = VK_IMAGE_TILING_OPTIMAL,
        .usage = VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT |
                 VK_IMAGE_USAGE_SAMPLED_BIT,
        .sharingMode = VK_SHARING_MODE_EXCLUSIVE,
        .initialLayout = VK_IMAGE_LAYOUT_UNDEFINED,
    };
    VmaAllocationCreateInfo allocInfo = {
        .usage = VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE,
    };
    if (vmaCreateImage(getAllocator(), &imgInfo, &allocInfo,
                       &scene.shadowImage, &scene.shadowAllocation,
                       nullptr) != VK_SUCCESS) {
        std::cerr << "Failed to create shadow image\n";
        return false;
    }

    VkImageViewCreateInfo viewInfo = {
        .sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO,
        .image = scene.shadowImage,
        .viewType = VK_IMAGE_VIEW_TYPE_2D,
        .format = VK_FORMAT_D32_SFLOAT,
        .subresourceRange = {
            .aspectMask = VK_IMAGE_ASPECT_DEPTH_BIT,
            .baseMipLevel = 0, .levelCount = 1,
            .baseArrayLayer = 0, .layerCount = 1,
        },
    };
    if (vkCreateImageView(getDevice(), &viewInfo, nullptr,
                          &scene.shadowView) != VK_SUCCESS) {
        std::cerr << "Failed to create shadow image view\n";
        return false;
    }

    VkSamplerCreateInfo samplerInfo = {
        .sType = VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO,
        .magFilter = VK_FILTER_NEAREST,
        .minFilter = VK_FILTER_NEAREST,
        .mipmapMode = VK_SAMPLER_MIPMAP_MODE_LINEAR,
        .addressModeU = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_BORDER,
        .addressModeV = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_BORDER,
        .addressModeW = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_BORDER,
        .compareEnable = VK_TRUE,
        .compareOp = VK_COMPARE_OP_LESS,
        .borderColor = VK_BORDER_COLOR_FLOAT_OPAQUE_WHITE,
        .unnormalizedCoordinates = VK_FALSE,
    };
    if (vkCreateSampler(getDevice(), &samplerInfo, nullptr,
                        &scene.shadowSampler) != VK_SUCCESS) {
        std::cerr << "Failed to create shadow sampler\n";
        return false;
    }
    return true;
}

bool createShadowPipeline() {
    using namespace graphics::internal;

    const std::string shadersDir = getShadersDir();
    VkShaderModule vertModule = loadShaderModule(shadersDir + "/shadow.vert.spv");
    if (vertModule == VK_NULL_HANDLE) {
        std::cerr << "Failed to load shadow.vert\n";
        return false;
    }

    const VkPipelineShaderStageCreateInfo stage = {
        .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
        .stage = VK_SHADER_STAGE_VERTEX_BIT,
        .module = vertModule,
        .pName = "main",
    };

    const VkVertexInputBindingDescription binding = {
        .binding = 0, .stride = sizeof(geometry::Vertex),
        .inputRate = VK_VERTEX_INPUT_RATE_VERTEX,
    };
    const VkVertexInputAttributeDescription attr = {
        .location = 0, .binding = 0,
        .format = VK_FORMAT_R32G32B32_SFLOAT,
        .offset = offsetof(geometry::Vertex, position),
    };
    const VkPipelineVertexInputStateCreateInfo vertexInput = {
        .sType = VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO,
        .vertexBindingDescriptionCount = 1, .pVertexBindingDescriptions = &binding,
        .vertexAttributeDescriptionCount = 1, .pVertexAttributeDescriptions = &attr,
    };

    const VkPipelineInputAssemblyStateCreateInfo inputAssembly = {
        .sType = VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO,
        .topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST,
    };

    const VkPipelineViewportStateCreateInfo viewportState = {
        .sType = VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO,
        .viewportCount = 1, .scissorCount = 1,
    };

    // ИСПРАВЛЕНО: Поставили VK_CULL_MODE_NONE, чтобы конус точно попадал в карту теней
    const VkPipelineRasterizationStateCreateInfo rasterizer = {
        .sType = VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO,
        .polygonMode = VK_POLYGON_MODE_FILL,
        .cullMode = VK_CULL_MODE_FRONT_BIT,
        .frontFace = VK_FRONT_FACE_COUNTER_CLOCKWISE,
        .depthBiasEnable = VK_TRUE,
        .lineWidth = 1.0f,
    };

    const VkPipelineMultisampleStateCreateInfo multisample = {
        .sType = VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO,
        .rasterizationSamples = VK_SAMPLE_COUNT_1_BIT,
    };

    const VkPipelineDepthStencilStateCreateInfo depthStencil = {
        .sType = VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO,
        .depthTestEnable = VK_TRUE,
        .depthWriteEnable = VK_TRUE,
        .depthCompareOp = VK_COMPARE_OP_LESS_OR_EQUAL,
    };

    const VkPipelineColorBlendStateCreateInfo colorBlend = {
        .sType = VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO,
        .attachmentCount = 0,
    };

    const VkDynamicState dynamicStates[] = {
        VK_DYNAMIC_STATE_VIEWPORT,
        VK_DYNAMIC_STATE_SCISSOR,
        VK_DYNAMIC_STATE_DEPTH_BIAS,
    };
    const VkPipelineDynamicStateCreateInfo dynamicState = {
        .sType = VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO,
        .dynamicStateCount = 3, .pDynamicStates = dynamicStates,
    };

    const VkPushConstantRange pcRange = {
        .stageFlags = VK_SHADER_STAGE_VERTEX_BIT,
        .offset = 0, .size = sizeof(math::Mat4),
    };
    const VkPipelineLayoutCreateInfo plInfo = {
        .sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
        .pushConstantRangeCount = 1, .pPushConstantRanges = &pcRange,
    };
    if (vkCreatePipelineLayout(getDevice(), &plInfo, nullptr,
                               &scene.shadowPipelineLayout) != VK_SUCCESS) {
        vkDestroyShaderModule(getDevice(), vertModule, nullptr);
        return false;
    }

    const VkPipelineRenderingCreateInfo renderingInfo = {
        .sType = VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO,
        .colorAttachmentCount = 0,
        .depthAttachmentFormat = VK_FORMAT_D32_SFLOAT,
    };

    const VkGraphicsPipelineCreateInfo pipelineInfo = {
        .sType = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO,
        .pNext = &renderingInfo,
        .stageCount = 1, .pStages = &stage,
        .pVertexInputState = &vertexInput,
        .pInputAssemblyState = &inputAssembly,
        .pViewportState = &viewportState,
        .pRasterizationState = &rasterizer,
        .pMultisampleState = &multisample,
        .pDepthStencilState = &depthStencil,
        .pColorBlendState = &colorBlend,
        .pDynamicState = &dynamicState,
        .layout = scene.shadowPipelineLayout,
    };

    VkResult res = vkCreateGraphicsPipelines(getDevice(), VK_NULL_HANDLE,
                                             1, &pipelineInfo, nullptr,
                                             &scene.shadowPipeline);
    vkDestroyShaderModule(getDevice(), vertModule, nullptr);
    return res == VK_SUCCESS;

}

bool createDescriptorSetLayout() {
    using namespace graphics::internal;

    const VkDescriptorSetLayoutBinding bindings[] = {
        { .binding = 0,
          .descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC,
          .descriptorCount = 1,
          .stageFlags = VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT },
        { .binding = 1,
          .descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
          .descriptorCount = 1,
          .stageFlags = VK_SHADER_STAGE_FRAGMENT_BIT },
        { .binding = 2,
          .descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER,
          .descriptorCount = 1,
          .stageFlags = VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT },
        { .binding = 3,
          .descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
          .descriptorCount = 1,
          .stageFlags = VK_SHADER_STAGE_FRAGMENT_BIT },
    };

    const VkDescriptorSetLayoutCreateInfo layoutInfo = {
        .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
        .bindingCount = 4,
        .pBindings = bindings,
    };
    return vkCreateDescriptorSetLayout(getDevice(), &layoutInfo, nullptr,
                                       &scene.descriptorSetLayout) == VK_SUCCESS;
}

bool createDescriptorSet() {
    using namespace graphics::internal;

    const VkDescriptorPoolSize poolSizes[] = {
        { VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC, 1 },
        { VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 1 },
        { VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 2 },
    };
    const VkDescriptorPoolCreateInfo poolInfo = {
        .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO,
        .maxSets = 1,
        .poolSizeCount = 3,
        .pPoolSizes = poolSizes,
    };
    if (vkCreateDescriptorPool(getDevice(), &poolInfo, nullptr,
                               &scene.descriptorPool) != VK_SUCCESS) {
        return false;
    }

    const VkDescriptorSetAllocateInfo allocInfo = {
        .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,
        .descriptorPool = scene.descriptorPool,
        .descriptorSetCount = 1,
        .pSetLayouts = &scene.descriptorSetLayout,
    };
    if (vkAllocateDescriptorSets(getDevice(), &allocInfo,
                                 &scene.descriptorSet) != VK_SUCCESS) {
        return false;
    }

    const VkDescriptorBufferInfo modelBufInfo = {
        .buffer = scene.modelPropsUBO.buffer,
        .offset = 0,
        .range = kModelPropsStride,
    };
    const VkDescriptorBufferInfo cameraBufInfo = {
        .buffer = scene.cameraUBO.buffer,
        .offset = 0,
        .range = sizeof(CameraUBO),
    };

    const graphics::Texture& tex = scene.textures[state.selectedTexture];
    const VkDescriptorImageInfo imageInfo = {
        .sampler = tex.sampler,
        .imageView = tex.view,
        .imageLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
    };
    const VkDescriptorImageInfo shadowImageInfo = {
        .sampler = scene.shadowSampler,
        .imageView = scene.shadowView,
        .imageLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
    };

    const VkWriteDescriptorSet writes[] = {
        { .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
          .dstSet = scene.descriptorSet, .dstBinding = 0,
          .descriptorCount = 1,
          .descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC,
          .pBufferInfo = &modelBufInfo },
        { .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
          .dstSet = scene.descriptorSet, .dstBinding = 1,
          .descriptorCount = 1,
          .descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
          .pImageInfo = &imageInfo },
        { .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
          .dstSet = scene.descriptorSet, .dstBinding = 2,
          .descriptorCount = 1,
          .descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER,
          .pBufferInfo = &cameraBufInfo },
        { .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
          .dstSet = scene.descriptorSet, .dstBinding = 3,
          .descriptorCount = 1,
          .descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
          .pImageInfo = &shadowImageInfo },
    };
    vkUpdateDescriptorSets(getDevice(), 4, writes, 0, nullptr);
    return true;
}

void updateTextureBinding() {
    using namespace graphics::internal;
    const graphics::Texture& tex = scene.textures[state.selectedTexture];
    const VkDescriptorImageInfo imageInfo = {
        .sampler = tex.sampler,
        .imageView = tex.view,
        .imageLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
    };
    const VkWriteDescriptorSet write = {
        .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
        .dstSet = scene.descriptorSet, .dstBinding = 1,
        .descriptorCount = 1,
        .descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
        .pImageInfo = &imageInfo,
    };
    vkUpdateDescriptorSets(getDevice(), 1, &write, 0, nullptr);
}

} // namespace

bool initialize() {
    using namespace graphics::internal;

    // --- Конус ---
    scene.mesh = geometry::createCone(1.0f, 2.0f, 50);
    scene.indexCount = static_cast<uint32_t>(scene.mesh.indices.size());

    const VkDeviceSize vbSize = sizeof(geometry::Vertex) * scene.mesh.vertices.size();
    scene.vertexBuffer = createBuffer(
        vbSize,
        VK_BUFFER_USAGE_TRANSFER_DST_BIT | VK_BUFFER_USAGE_VERTEX_BUFFER_BIT,
        VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE, 0);
    if (scene.vertexBuffer.buffer == VK_NULL_HANDLE) return false;
    uploadToBuffer(scene.vertexBuffer, scene.mesh.vertices.data(), vbSize);

    const VkDeviceSize ibSize = sizeof(uint32_t) * scene.mesh.indices.size();
    scene.indexBuffer = createBuffer(
        ibSize,
        VK_BUFFER_USAGE_TRANSFER_DST_BIT | VK_BUFFER_USAGE_INDEX_BUFFER_BIT,
        VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE, 0);
    if (scene.indexBuffer.buffer == VK_NULL_HANDLE) return false;
    uploadToBuffer(scene.indexBuffer, scene.mesh.indices.data(), ibSize);

    // --- Пол ---
    scene.floorMesh = geometry::createPlane(10.0f, 8.0f);
    scene.floorIndexCount = static_cast<uint32_t>(scene.floorMesh.indices.size());

    const VkDeviceSize fvbSize = sizeof(geometry::Vertex) * scene.floorMesh.vertices.size();
    scene.floorVertexBuffer = createBuffer(
        fvbSize,
        VK_BUFFER_USAGE_TRANSFER_DST_BIT | VK_BUFFER_USAGE_VERTEX_BUFFER_BIT,
        VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE, 0);
    if (scene.floorVertexBuffer.buffer == VK_NULL_HANDLE) return false;
    uploadToBuffer(scene.floorVertexBuffer, scene.floorMesh.vertices.data(), fvbSize);

    const VkDeviceSize fibSize = sizeof(uint32_t) * scene.floorMesh.indices.size();
    scene.floorIndexBuffer = createBuffer(
        fibSize,
        VK_BUFFER_USAGE_TRANSFER_DST_BIT | VK_BUFFER_USAGE_INDEX_BUFFER_BIT,
        VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE, 0);
    if (scene.floorIndexBuffer.buffer == VK_NULL_HANDLE) return false;
    uploadToBuffer(scene.floorIndexBuffer, scene.floorMesh.indices.data(), fibSize);

    // --- UBO ---
    scene.cameraUBO = createBuffer(
        sizeof(CameraUBO),
        VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT,
        VMA_MEMORY_USAGE_AUTO,
        VMA_ALLOCATION_CREATE_HOST_ACCESS_SEQUENTIAL_WRITE_BIT |
            VMA_ALLOCATION_CREATE_MAPPED_BIT);
    if (scene.cameraUBO.buffer == VK_NULL_HANDLE) return false;

    scene.modelPropsUBO = createBuffer(
        kModelPropsStride * 2,
        VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT,
        VMA_MEMORY_USAGE_AUTO,
        VMA_ALLOCATION_CREATE_HOST_ACCESS_SEQUENTIAL_WRITE_BIT |
            VMA_ALLOCATION_CREATE_MAPPED_BIT);
    if (scene.modelPropsUBO.buffer == VK_NULL_HANDLE) return false;

    // --- Текстуры ---
    scene.textures.push_back(graphics::loadTexture("assets/brick", "Brick"));
    scene.textures.push_back(graphics::loadTexture("assets/wood.jpg",  "Wood"));
    scene.textures.push_back(graphics::loadTexture("assets/metal.png", "Metal"));

    std::vector<graphics::Texture> loaded;
    for (auto& t : scene.textures) {
        if (t.view != VK_NULL_HANDLE) {
            loaded.push_back(std::move(t));
        } else {
            graphics::destroyTexture(t);
        }
    }
    scene.textures = std::move(loaded);
    if (scene.textures.empty()) {
        std::cerr << "No textures loaded!\n";
        return false;
    }
    state.selectedTexture = 0;

    // --- Shadow ---
    if (!createShadowMap())      return false;
    if (!createShadowPipeline()) return false;

    // --- Дескрипторы и пайплайн ---
    if (!createDescriptorSetLayout()) return false;
    if (!createDescriptorSet())      return false;
    if (!createPipeline())           return false;

    return true;
}

void shutdown() {
    using namespace graphics::internal;
    vkDeviceWaitIdle(getDevice());

    if (scene.shadowPipeline != VK_NULL_HANDLE)
        vkDestroyPipeline(getDevice(), scene.shadowPipeline, nullptr);
    if (scene.shadowPipelineLayout != VK_NULL_HANDLE)
        vkDestroyPipelineLayout(getDevice(), scene.shadowPipelineLayout, nullptr);
    if (scene.shadowSampler != VK_NULL_HANDLE)
        vkDestroySampler(getDevice(), scene.shadowSampler, nullptr);
    if (scene.shadowView != VK_NULL_HANDLE)
        vkDestroyImageView(getDevice(), scene.shadowView, nullptr);
    if (scene.shadowImage != VK_NULL_HANDLE)
        vmaDestroyImage(getAllocator(), scene.shadowImage, scene.shadowAllocation);

    if (scene.pipeline != VK_NULL_HANDLE)
        vkDestroyPipeline(getDevice(), scene.pipeline, nullptr);
    if (scene.pipelineLayout != VK_NULL_HANDLE)
        vkDestroyPipelineLayout(getDevice(), scene.pipelineLayout, nullptr);
    if (scene.descriptorPool != VK_NULL_HANDLE)
        vkDestroyDescriptorPool(getDevice(), scene.descriptorPool, nullptr);
    if (scene.descriptorSetLayout != VK_NULL_HANDLE)
        vkDestroyDescriptorSetLayout(getDevice(), scene.descriptorSetLayout, nullptr);

    for (auto& t : scene.textures) graphics::destroyTexture(t);

    destroyBuffer(scene.modelPropsUBO);
    destroyBuffer(scene.cameraUBO);
    destroyBuffer(scene.floorIndexBuffer);
    destroyBuffer(scene.floorVertexBuffer);
    destroyBuffer(scene.indexBuffer);
    destroyBuffer(scene.vertexBuffer);
}

void update([[maybe_unused]] double time) {
    ImGui::Begin("Shadow Lab");

    if (ImGui::CollapsingHeader("Camera", ImGuiTreeNodeFlags_DefaultOpen)) {
        ImGui::SliderFloat("Yaw",      &state.cameraYaw,      -180.0f, 180.0f);
        ImGui::SliderFloat("Pitch",    &state.cameraPitch,    -89.0f,  89.0f);
        ImGui::SliderFloat("Distance", &state.cameraDistance, 1.0f,    20.0f);
        ImGui::SliderFloat("FOV",      &state.cameraFov,      10.0f,   120.0f);
    }

    if (ImGui::CollapsingHeader("Directional light", ImGuiTreeNodeFlags_DefaultOpen)) {
        ImGui::SliderFloat3("Direction", &state.lightDirection.x, -1.0f, 1.0f);
        ImGui::ColorEdit3  ("Color",     &state.lightColor.x);
        ImGui::SliderFloat ("Intensity", &state.lightIntensity, 0.0f, 5.0f);
    }

    if (ImGui::CollapsingHeader("Shadow", ImGuiTreeNodeFlags_DefaultOpen)) {
        ImGui::SliderFloat("Orthographic half-size", &state.shadowOrthoArea, 1.0f, 20.0f);
        ImGui::SliderFloat("Depth bias constant", &state.depthBiasConstant, 0.0f, 5.0f);
        ImGui::SliderFloat("Depth bias slope",    &state.depthBiasSlope,    0.0f, 5.0f);
        ImGui::SliderFloat("Receiver depth bias",   &state.shadowReceiverBias, 0.0f, 0.01f, "%.4f");
    }

    if (ImGui::CollapsingHeader("Object", ImGuiTreeNodeFlags_DefaultOpen)) {
        ImGui::SliderFloat("Yaw",   &state.objectYaw,   -180.0f, 180.0f);
        ImGui::SliderFloat("Pitch", &state.objectPitch, -180.0f, 180.0f);
        ImGui::SliderFloat("Scale", &state.objectScale, 0.1f,    5.0f);
        ImGui::ColorEdit3("Tint",          &state.materialTint.x);
        ImGui::ColorEdit3("Specular color", &state.specularColor.x);
        ImGui::SliderFloat("Shininess", &state.shininess, 1.0f, 256.0f);
    }

    if (ImGui::CollapsingHeader("Texture", ImGuiTreeNodeFlags_DefaultOpen)) {
        int prev = state.selectedTexture;
        const char* preview = scene.textures[state.selectedTexture].name.c_str();
        if (ImGui::BeginCombo("Texture", preview)) {
            for (int i = 0; i < static_cast<int>(scene.textures.size()); ++i) {
                const bool sel = (i == state.selectedTexture);
                if (ImGui::Selectable(scene.textures[i].name.c_str(), sel)) {
                    state.selectedTexture = i;
                }
                if (sel) ImGui::SetItemDefaultFocus();
            }
            ImGui::EndCombo();
        }
        if (prev != state.selectedTexture) {
            updateTextureBinding();
        }

        ImGui::Separator();
        ImGui::Checkbox("Non-trivial sampling (LOD bias + tiling)", &state.useNonTrivial);
        if (state.useNonTrivial) {
            ImGui::SliderFloat("LOD bias", &state.lodBias, -4.0f, 6.0f);
        }
    }

    if (ImGui::CollapsingHeader("Ambient", ImGuiTreeNodeFlags_DefaultOpen)) {
        ImGui::ColorEdit3  ("Color",     &state.ambientColor.x);
        ImGui::SliderFloat ("Intensity", &state.ambientIntensity, 0.0f, 1.0f);
    }

    ImGui::End();
}

void render(const graphics::internal::FrameData& fd) {
    using namespace graphics::internal;

    const VkExtent2D extent = getSwapchainExtent();
    const float aspect = static_cast<float>(extent.width) / static_cast<float>(extent.height);

    // --- Камера ---
    const float yaw   = math::radians(state.cameraYaw);
    const float pitch = math::radians(state.cameraPitch);
    const float cosPitch = std::cos(pitch);
    math::Vec3 eye = {
        state.cameraDistance * cosPitch * std::sin(yaw),
        state.cameraDistance * std::sin(pitch),
        state.cameraDistance * cosPitch * std::cos(yaw),
    };
    const math::Mat4 view = math::Mat4::lookAt(eye, {0,0,0}, {0,1,0});
    const math::Mat4 proj = math::Mat4::perspective(
        math::radians(state.cameraFov), aspect, 0.1f, 100.0f);

    // --- Матрица света (ИСПРАВЛЕНО) ---
    math::Vec3 sunDir = math::normalize(state.lightDirection);
    if (sunDir.x == 0.0f && sunDir.y == 0.0f && sunDir.z == 0.0f) {
        sunDir = math::normalize({ -0.3f, -1.0f, -0.5f });
    }
    
    math::Vec3 lightPos = sunDir * -5.0f; 
    const math::Vec3 lightUp = std::fabs(sunDir.y) > 0.98f
        ? math::Vec3{ 0.0f, 0.0f, 1.0f }
        : math::Vec3{ 0.0f, 1.0f, 0.0f };

    math::Mat4 lightView = math::Mat4::lookAt(lightPos, {0,0,0}, lightUp);
    math::Mat4 lightProj = math::Mat4::ortho(
        -state.shadowOrthoArea, state.shadowOrthoArea,
        -state.shadowOrthoArea, state.shadowOrthoArea,
        0.1f, 50.0f);
    math::Mat4 lightSpace = math::Mat4::multiply(lightProj, lightView);

    // --- CameraUBO ---
    CameraUBO cam{};
    cam.view = view;
    cam.proj = proj;
    cam.lightSpaceMatrix = lightSpace;
    cam.cameraPos = eye;
    cam.lightDirection = sunDir;
    cam.lightColor = {
        state.lightColor.x * state.lightIntensity,
        state.lightColor.y * state.lightIntensity,
        state.lightColor.z * state.lightIntensity,
    };
    cam.ambientColor = {
        state.ambientColor.x * state.ambientIntensity,
        state.ambientColor.y * state.ambientIntensity,
        state.ambientColor.z * state.ambientIntensity,
    };
    cam.shadowParams = { state.shadowReceiverBias, 0.0f, 0.0f, 0.0f };
    updateUniformBuffer(scene.cameraUBO, &cam, sizeof(cam));

    // --- ModelProps (конус + пол) ---
    math::Mat4 coneModel = math::Mat4::identity();
    coneModel = math::Mat4::multiply(math::Mat4::rotateY(math::radians(state.objectYaw)), coneModel);
    coneModel = math::Mat4::multiply(math::Mat4::rotateX(math::radians(state.objectPitch)), coneModel);
    coneModel = math::Mat4::multiply(
        math::Mat4::scale({state.objectScale, state.objectScale, state.objectScale}), coneModel);
    float lift = 1.0f * state.objectScale; 
    coneModel = math::Mat4::multiply(math::Mat4::translate({0.0f, lift, 0.0f}), coneModel);

    math::Mat4 floorModel = math::Mat4::translate({0.0f, -0.01f, 0.0f});

    ModelProps props[2] = {};
    props[0].model = coneModel;
    props[0].materialAlbedo = state.materialTint;
    props[0].materialShininess = state.shininess;
    props[0].specularColor = state.specularColor;

    props[1].model = floorModel;
    props[1].materialAlbedo = { 0.8f, 0.8f, 0.8f };
    props[1].materialShininess = 8.0f;
    props[1].specularColor = { 0.2f, 0.2f, 0.2f };

    updateUniformBuffer(scene.modelPropsUBO, props, sizeof(props));

    // --- Командный буфер ---
    VkCommandBuffer cb = fd.command_buffer;
    vkResetCommandBuffer(cb, 0);

    const VkCommandBufferBeginInfo beginInfo = {
        .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
        .flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT,
    };
    vkBeginCommandBuffer(cb, &beginInfo);

    // ============ SHADOW PASS (dynamic rendering) ============
    {
        const bool wasRendered = scene.shadowMapHasBeenRendered;
        VkImageMemoryBarrier barrier = {
            .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER,
            .pNext = nullptr,
            .srcAccessMask = wasRendered ? VK_ACCESS_SHADER_READ_BIT : 0,
            .dstAccessMask = VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT,
            .oldLayout = wasRendered
                ? VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL
                : VK_IMAGE_LAYOUT_UNDEFINED,
            .newLayout = VK_IMAGE_LAYOUT_DEPTH_ATTACHMENT_OPTIMAL,
            .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
            .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
            .image = scene.shadowImage,
            .subresourceRange = {
                .aspectMask = VK_IMAGE_ASPECT_DEPTH_BIT,
                .baseMipLevel = 0, .levelCount = 1,
                .baseArrayLayer = 0, .layerCount = 1,
            },
        };
        vkCmdPipelineBarrier(cb,
            wasRendered ? VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT
                        : VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT,
            VK_PIPELINE_STAGE_EARLY_FRAGMENT_TESTS_BIT,
            0, 0, nullptr, 0, nullptr, 1, &barrier);
    }

    {
        VkRenderingAttachmentInfo depthAttachment = {
            .sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO,
            .imageView = scene.shadowView,
            .imageLayout = VK_IMAGE_LAYOUT_DEPTH_ATTACHMENT_OPTIMAL,
            .loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR,
            .storeOp = VK_ATTACHMENT_STORE_OP_STORE,
            .clearValue = { .depthStencil = {1.0f, 0} },
        };
        VkRenderingInfo renderingInfo = {
            .sType = VK_STRUCTURE_TYPE_RENDERING_INFO,
            .renderArea = { {0,0}, {scene.shadowSize, scene.shadowSize} },
            .layerCount = 1,
            .colorAttachmentCount = 0,
            .pDepthAttachment = &depthAttachment,
        };
        vkCmdBeginRendering(cb, &renderingInfo);

        const VkViewport vp = { 0, 0,
            float(scene.shadowSize), float(scene.shadowSize), 0, 1 };
        vkCmdSetViewport(cb, 0, 1, &vp);
        const VkRect2D sc = { {0,0}, {scene.shadowSize, scene.shadowSize} };
        vkCmdSetScissor(cb, 0, 1, &sc);

        vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_GRAPHICS, scene.shadowPipeline);
        vkCmdSetDepthBias(cb, state.depthBiasConstant, 0.0f, state.depthBiasSlope);

        {
            math::Mat4 mvp = math::Mat4::multiply(lightSpace, props[0].model);
            vkCmdPushConstants(cb, scene.shadowPipelineLayout,
                               VK_SHADER_STAGE_VERTEX_BIT, 0, sizeof(mvp), &mvp);
            VkDeviceSize offsets[] = {0};
            vkCmdBindVertexBuffers(cb, 0, 1, &scene.vertexBuffer.buffer, offsets);
            vkCmdBindIndexBuffer(cb, scene.indexBuffer.buffer, 0, VK_INDEX_TYPE_UINT32);
            vkCmdDrawIndexed(cb, scene.indexCount, 1, 0, 0, 0);
        }


        vkCmdEndRendering(cb);
        scene.shadowMapHasBeenRendered = true;
    }

    {
        VkImageMemoryBarrier barrier = {
            .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER,
            .pNext = nullptr,
            .srcAccessMask = VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT,
            .dstAccessMask = VK_ACCESS_SHADER_READ_BIT,
            .oldLayout = VK_IMAGE_LAYOUT_DEPTH_ATTACHMENT_OPTIMAL,
            .newLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
            .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
            .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
            .image = scene.shadowImage,
            .subresourceRange = {
                .aspectMask = VK_IMAGE_ASPECT_DEPTH_BIT,
                .baseMipLevel = 0, .levelCount = 1,
                .baseArrayLayer = 0, .layerCount = 1,
            },
        };
        vkCmdPipelineBarrier(cb,
            VK_PIPELINE_STAGE_EARLY_FRAGMENT_TESTS_BIT |
                VK_PIPELINE_STAGE_LATE_FRAGMENT_TESTS_BIT,
            VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT,
            0, 0, nullptr, 0, nullptr, 1, &barrier);
    }

    // ============ MAIN PASS ============
    const VkClearValue clearValues[] = {
        { .color = {{0.05f, 0.05f, 0.08f, 1.0f}} },
        { .depthStencil = {1.0f, 0} },
    };
    const VkRenderPassBeginInfo renderPassBegin = {
        .sType = VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO,
        .renderPass = getRenderPass(),
        .framebuffer = fd.framebuffer,
        .renderArea = { .offset = {0, 0}, .extent = extent },
        .clearValueCount = 2,
        .pClearValues = clearValues,
    };
    vkCmdBeginRenderPass(cb, &renderPassBegin, VK_SUBPASS_CONTENTS_INLINE);

    vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_GRAPHICS, scene.pipeline);

    const VkViewport viewport = {
        .x = 0.0f, .y = 0.0f,
        .width  = static_cast<float>(extent.width),
        .height = static_cast<float>(extent.height),
        .minDepth = 0.0f, .maxDepth = 1.0f,
    };
    vkCmdSetViewport(cb, 0, 1, &viewport);
    const VkRect2D scissor = { .offset = {0, 0}, .extent = extent };
    vkCmdSetScissor(cb, 0, 1, &scissor);

    // Конус: offset = 0
    {
        const uint32_t dynamicOffset = 0;
        vkCmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_GRAPHICS,
                                scene.pipelineLayout, 0, 1, &scene.descriptorSet,
                                1, &dynamicOffset);

        PushConstants pc = {
            .sampleMode = state.useNonTrivial ? 1 : 0,
            .lodBias    = state.lodBias,
        };
        vkCmdPushConstants(cb, scene.pipelineLayout, VK_SHADER_STAGE_FRAGMENT_BIT,
                           0, sizeof(pc), &pc);

        const VkDeviceSize offsets[] = {0};
        vkCmdBindVertexBuffers(cb, 0, 1, &scene.vertexBuffer.buffer, offsets);
        vkCmdBindIndexBuffer(cb, scene.indexBuffer.buffer, 0, VK_INDEX_TYPE_UINT32);
        vkCmdDrawIndexed(cb, scene.indexCount, 1, 0, 0, 0);
    }

    // Пол: offset = 256
    {
        const uint32_t dynamicOffset = 256;
        vkCmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_GRAPHICS,
                                scene.pipelineLayout, 0, 1, &scene.descriptorSet,
                                1, &dynamicOffset);

        PushConstants pc = { .sampleMode = 0, .lodBias = 0.0f };
        vkCmdPushConstants(cb, scene.pipelineLayout, VK_SHADER_STAGE_FRAGMENT_BIT,
                           0, sizeof(pc), &pc);

        const VkDeviceSize offsets[] = {0};
        vkCmdBindVertexBuffers(cb, 0, 1, &scene.floorVertexBuffer.buffer, offsets);
        vkCmdBindIndexBuffer(cb, scene.floorIndexBuffer.buffer, 0, VK_INDEX_TYPE_UINT32);
        vkCmdDrawIndexed(cb, scene.floorIndexCount, 1, 0, 0, 0);
    }

    vkCmdEndRenderPass(cb);
    vkEndCommandBuffer(cb);
}

} // namespace application