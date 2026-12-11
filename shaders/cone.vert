#version 450

layout(location = 0) in vec3 inPosition;
layout(location = 1) in vec3 inNormal;
layout(location = 2) in vec2 inUV;

layout(set = 0, binding = 0) uniform ModelProps {
    mat4 model;
    vec3 materialAlbedo; float materialShininess;
    vec3 specularColor;  float _p0;
    int  textureIndex;   int _p1[3];
} mp;

layout(set = 0, binding = 2) uniform CameraUBO {
    mat4 view;
    mat4 proj;
    mat4 lightSpaceMatrix;
    vec3 cameraPos;      float _c0;
    vec3 lightDirection; float _c1;
    vec3 lightColor;     float _c2;
    vec3 ambientColor;   float _c3;
    vec4 shadowParams;
} cam;

layout(location = 0) out vec3 fragNormal;
layout(location = 1) out vec3 fragWorldPos;
layout(location = 2) out vec2 fragUV;

void main() {
    vec4 world = mp.model * vec4(inPosition, 1.0);
    gl_Position = cam.proj * cam.view * world;
    fragNormal = normalize(mat3(mp.model) * inNormal);
    fragWorldPos = world.xyz;
    fragUV = inUV;
}