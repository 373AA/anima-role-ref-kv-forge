/**
 * 机位角度工具（第 8 项「灯光天幕」用的最小子集）
 *
 * 出自上游 AHEKOT/ComfyUI_VNCCS_Utils 的 web/camera_control/utils.mjs。
 * 这里只保留「机位状态规范化 + 机位方向 → 天幕旋转」这一段，上游同文件里的
 * 雷达几何（computeRadarGeometry 等）、随机机位（randomizeCameraState）没有移植，
 * 因为 Forge 面板用的是自己的机位控件（数值 yaw/pitch），不需要那套交互。
 *
 * 约定与上游一致：azimuth 0 = 正面视图，90 = 右侧，45° 为一档；
 * elevation 0 = 平视，-30 低机位，30 抬升，60 高机位。
 */

export const AZIMUTH_STEPS = Object.freeze([0, 45, 90, 135, 180, 225, 270, 315]);
export const ELEVATION_STEPS = Object.freeze([-30, 0, 30, 60]);
export const DISTANCE_OPTIONS = Object.freeze(["close-up", "medium shot", "wide shot"]);

export const DEFAULT_CAMERA_STATE = Object.freeze({
    azimuth: 0,
    elevation: 0,
    distance: "medium shot",
});

const clamp = (value, min, max) => Math.min(max, Math.max(min, value));

function closestValue(values, value) {
    return values.reduce((closest, candidate) => (
        Math.abs(candidate - value) < Math.abs(closest - value) ? candidate : closest
    ));
}

export function normalizeCameraState(value = {}) {
    const rawAzimuth = Number(value?.azimuth);
    const normalizedAzimuth = Number.isFinite(rawAzimuth)
        ? ((rawAzimuth % 360) + 360) % 360
        : DEFAULT_CAMERA_STATE.azimuth;
    const azimuth = closestValue(
        AZIMUTH_STEPS,
        normalizedAzimuth > 337.5 ? 0 : normalizedAzimuth,
    );

    const rawElevation = Number(value?.elevation);
    const elevation = closestValue(
        ELEVATION_STEPS,
        Number.isFinite(rawElevation) ? rawElevation : DEFAULT_CAMERA_STATE.elevation,
    );

    const distance = DISTANCE_OPTIONS.includes(value?.distance)
        ? value.distance
        : DEFAULT_CAMERA_STATE.distance;

    return { azimuth, elevation, distance };
}

export function cameraStateToSkydomeRotation(state) {
    const normalized = normalizeCameraState(state);
    return {
        yawDegrees: -normalized.azimuth,
        pitchDegrees: normalized.elevation,
    };
}

const CAMERA_PROMPT_AZIMUTHS = Object.freeze([
    [["front-right quarter view", "front-right three-quarter angle"], 45],
    [["back-right quarter view", "back-right three-quarter angle"], 135],
    [["back-left quarter view", "back-left three-quarter angle"], 225],
    [["front-left quarter view", "front-left three-quarter angle"], 315],
    [["right side view", "from the right side"], 90],
    [["left side view", "from the left side"], 270],
    [["front view", "from the front"], 0],
    [["back view", "from the back"], 180],
]);

const CAMERA_PROMPT_ELEVATIONS = Object.freeze([
    [["low-angle shot", "low angle"], -30],
    [["eye-level shot", "eye level"], 0],
    [["elevated shot", "elevated angle"], 30],
    [["high-angle shot", "high angle"], 60],
]);

const CAMERA_PROMPT_DISTANCES = Object.freeze([
    [["close-up"], "close-up"],
    [["medium shot"], "medium shot"],
    [["wide shot"], "wide shot"],
]);

function findPromptCameraValue(text, mappings, fallback) {
    for (const [phrases, value] of mappings) {
        if (phrases.some(phrase => text.includes(phrase))) return value;
    }
    return fallback;
}

export function cameraStateFromPrompt(cameraPrompt) {
    const rawPrompt = String(cameraPrompt ?? "");
    const text = rawPrompt.replace(/\s+/g, " ").trim().toLowerCase();

    return normalizeCameraState({
        ...DEFAULT_CAMERA_STATE,
        azimuth: findPromptCameraValue(text, CAMERA_PROMPT_AZIMUTHS, DEFAULT_CAMERA_STATE.azimuth),
        elevation: findPromptCameraValue(text, CAMERA_PROMPT_ELEVATIONS, DEFAULT_CAMERA_STATE.elevation),
        distance: findPromptCameraValue(text, CAMERA_PROMPT_DISTANCES, DEFAULT_CAMERA_STATE.distance),
    });
}

export function cameraPromptToSkydomeRotation(cameraPrompt) {
    return cameraStateToSkydomeRotation(cameraStateFromPrompt(cameraPrompt));
}

export { clamp, closestValue };