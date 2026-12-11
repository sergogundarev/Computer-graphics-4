#version 450

layout(location = 0) in vec3 fragNormal;
layout(location = 1) in vec3 fragWorldPos;
layout(location = 2) in vec2 fragUV;

layout(location = 0) out vec4 outColor;

layout(set = 0, binding = 0) uniform ModelProps {
    mat4 model;
    vec3 materialAlbedo; float materialShininess;
    vec3 specularColor;  float _p0;
    int  textureIndex;   int _p1[3];
} mp;

layout(set = 0, binding = 1) uniform sampler2D texSampler;
layout(set = 0, binding = 3) uniform sampler2DShadow shadowMap;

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

layout(push_constant) uniform Push {
    int   sampleMode;
    float lodBias;
} pc;

void main() {
    // 1. Получаем цвет из текстуры
    vec3 albedo;
    if (pc.sampleMode == 1) {
        vec2 tiledUV = fragUV * 3.0;
        vec3 base = textureLod(texSampler, tiledUV, pc.lodBias).rgb;
        float w = 0.5 + 0.5 * sin(fragWorldPos.y * 8.0 + fragUV.x * 20.0);
        albedo = base * mix(1.0, w, 0.35);
    } else {
        albedo = texture(texSampler, fragUV).rgb;
    }
    albedo *= mp.materialAlbedo;

    // 2. Считаем тень
    vec4 lightSpacePos = cam.lightSpaceMatrix * vec4(fragWorldPos, 1.0);
    vec3 projCoords = lightSpacePos.xyz / lightSpacePos.w;
    projCoords = projCoords * 0.5 + 0.5;

    float shadowFactor = 1.0;
    
    // Если мы в пределах карты теней
    if (projCoords.z <= 1.0 && projCoords.x >= 0.0 && projCoords.x <= 1.0 && projCoords.y >= 0.0 && projCoords.y <= 1.0) {
        vec2 texelSize = 1.0 / vec2(textureSize(shadowMap, 0));
        float sum = 0.0;
        // PCF 3x3
        for (int x = -1; x <= 1; ++x) {
            for (int y = -1; y <= 1; ++y) {
                // Используем bias из UBO (cam.shadowParams.x), который задается в UI (по умолчанию 0.0015)
                sum += texture(shadowMap, vec3(projCoords.xy + vec2(x, y) * texelSize, projCoords.z - cam.shadowParams.x));
            }
        }
        shadowFactor = sum / 9.0;
    }

    // 3. Освещение (Блинн-Фонг)
    vec3 N = normalize(fragNormal);
    vec3 L = normalize(-cam.lightDirection);
    vec3 V = normalize(cam.cameraPos - fragWorldPos);
    vec3 H = normalize(L + V);

    vec3 ambient  = cam.ambientColor * albedo;
    float diff    = max(dot(N, L), 0.0);
    vec3 diffuse  = diff * cam.lightColor * albedo;
    float spec    = pow(max(dot(N, H), 0.0), mp.materialShininess);
    vec3 specular = spec * cam.lightColor * mp.specularColor;

    // Применяем тень
    vec3 result = ambient + shadowFactor * (diffuse + specular);
    outColor = vec4(result, 1.0);
}