import { timingSafeEqual } from "node:crypto";
import fs from "node:fs";
import http from "node:http";
import path from "node:path";
import { fileURLToPath } from "node:url";

const PLUGIN_DIR = path.dirname(fileURLToPath(import.meta.url));
const MAX_EVENTS = 100;
const SENSITIVE_KEY =
  /(auth|ticket|token|sign|open_?key|d2|a2|cookie|session|credential|password|secret)/i;
const LOOPBACK_HOSTS = new Set(["127.0.0.1", "::1", "localhost"]);
const GROUP_ID_PATTERN = /^\d{5,15}$/;

export const SCENE_PRIVATE = 1;
export const SCENE_GROUP = 3;
export const CMD_LOGIN = 1;
export const CMD_START_CALL = 4;
export const CMD_ACCEPT = 5;
export const CMD_QUIT = 8;
export const CMD_CLOSE = 10;
export const CMD_GET_ROOM_INFO = 13;
export const CMD_CLOSE_MIC = 22;
export const CMD_OPEN_MIC = 23;
export const CMD_PENETRATE = 55;

let logger = null;
let pluginContext = null;
let settings = null;
let controlToken = null;
let controlServer = null;
let avsdkService = null;
let kernelCore = null;
let kernelSession = null;
let listener = null;
let listenerId = null;
let activeSDKInvite = null;
let loginTimer = null;
let acceptTimer = null;
let openMicTimer = null;
let groupPolicy = defaultGroupPolicy();
const identityCache = new Map();
const pendingRoomInfoWaiters = new Map();

function defaultGroupPolicy() {
  return {
    autoAcceptInvites: false,
    allowedGroups: [],
    autoOpenMic: true,
  };
}

const state = {
  startedAt: null,
  listenerRegistered: false,
  listenerError: null,
  serviceAvailable: false,
  serviceNull: null,
  serviceMethods: [],
  eventCount: 0,
  events: [],
  avHost: idleAVHost(),
  call: idleCall(),
};
const recentSpeakerVolumes = new Map();

function idleAVHost() {
  return {
    loginPosted: false,
    kernelActionCount: 0,
    outputCount: 0,
    networkOutputCount: 0,
    inviteCallbackSeen: false,
    autoAcceptAttemptedAt: null,
    autoAcceptInviteAt: null,
    autoAcceptPostedAt: null,
    acceptOutputAt: null,
    enterRoomOutputAt: null,
    lastOutputCommand: null,
    lastRoomInfo: null,
    recentLogs: [],
    recentOutputs: [],
    lastError: null,
  };
}

function idleCall() {
  return {
    phase: "idle",
    callType: "private",
    sceneId: null,
    inviteAt: null,
    endedAt: null,
    endReason: null,
    inviteType: null,
    callerUid: null,
    callerUin: null,
    callerName: null,
    groupId: null,
    groupName: null,
    micOpen: null,
    participants: [],
    activeSpeakerUid: null,
    activeSpeakerUin: null,
    activeSpeakerName: null,
    activeSpeakerVolume: 0,
    activeSpeakerAt: null,
    identityResolvedAt: null,
    identityError: null,
  };
}

function normalizeGroupList(value) {
  if (Array.isArray(value)) {
    return value.map((item) => String(item ?? "").trim()).filter(Boolean);
  }
  if (typeof value === "string") {
    return value
      .split(",")
      .map((item) => item.trim())
      .filter(Boolean);
  }
  return [];
}

function parseBoolSetting(value, fallback) {
  if (value === undefined || value === null || value === "") return fallback;
  if (typeof value === "boolean") return value;
  const normalized = String(value).trim().toLowerCase();
  if (["1", "true", "yes", "on"].includes(normalized)) return true;
  if (["0", "false", "no", "off"].includes(normalized)) return false;
  return fallback;
}

function integerSetting(value, fallback, name) {
  if (value === undefined || value === null || value === "") return fallback;
  const parsed = Number(value);
  if (!Number.isInteger(parsed) || parsed < 1 || parsed > 65535) {
    throw new Error(`${name} must be an integer TCP port`);
  }
  return parsed;
}

export function parseBridgeSettings(env = process.env, pluginDir = PLUGIN_DIR) {
  let fileConfig = {};
  const configPath = path.join(pluginDir, "bridge-config.json");
  if (fs.existsSync(configPath)) {
    const parsed = JSON.parse(fs.readFileSync(configPath, "utf8"));
    if (!parsed || typeof parsed !== "object" || Array.isArray(parsed)) {
      throw new Error("bridge-config.json must contain an object");
    }
    fileConfig = parsed;
  }
  const controlHost = env.MAIBOT_QQ_CALL_BRIDGE_HOST || fileConfig.controlHost || "127.0.0.1";
  const avHost = env.MAIBOT_QQ_CALL_AV_HOST_HOST || fileConfig.avHost || "127.0.0.1";
  if (!LOOPBACK_HOSTS.has(controlHost) || !LOOPBACK_HOSTS.has(avHost)) {
    throw new Error("bridge endpoints must use a loopback host");
  }
  return {
    controlHost,
    controlPort: integerSetting(
      env.MAIBOT_QQ_CALL_BRIDGE_PORT || fileConfig.controlPort,
      6110,
      "bridge port",
    ),
    avHost,
    avPort: integerSetting(
      env.MAIBOT_QQ_CALL_AV_HOST_PORT || fileConfig.avPort,
      6111,
      "AV host port",
    ),
    token:
      typeof env.MAIBOT_QQ_CALL_BRIDGE_TOKEN === "string"
        ? env.MAIBOT_QQ_CALL_BRIDGE_TOKEN.trim()
        : "",
    tokenFile:
      env.MAIBOT_QQ_CALL_BRIDGE_TOKEN_FILE || fileConfig.tokenFile || "",
    groupAutoAcceptInvites: parseBoolSetting(
      env.MAIBOT_QQ_CALL_GROUP_AUTO_ACCEPT_INVITES ?? fileConfig.groupAutoAcceptInvites,
      false,
    ),
    groupAllowedGroups: normalizeGroupList(
      env.MAIBOT_QQ_CALL_GROUP_ALLOWED_GROUPS ?? fileConfig.groupAllowedGroups,
    ),
    groupAutoOpenMic: parseBoolSetting(
      env.MAIBOT_QQ_CALL_GROUP_AUTO_OPEN_MIC ?? fileConfig.groupAutoOpenMic,
      true,
    ),
  };
}

function loadControlToken(config) {
  const token = config.token || fs.readFileSync(config.tokenFile, "utf8").trim();
  if (Buffer.byteLength(token, "utf8") < 32) {
    throw new Error("bridge token is missing or shorter than 32 bytes");
  }
  return token;
}

function hasValidControlToken(req, expectedToken) {
  const header = req.headers.authorization ?? "";
  if (!header.startsWith("Bearer ")) return false;
  const supplied = Buffer.from(header.slice(7), "utf8");
  const expected = Buffer.from(expectedToken, "utf8");
  return supplied.length === expected.length && timingSafeEqual(supplied, expected);
}

function sendJson(res, statusCode, body) {
  const encoded = Buffer.from(JSON.stringify(body));
  res.writeHead(statusCode, {
    "Content-Type": "application/json; charset=utf-8",
    "Content-Length": encoded.byteLength,
    "Cache-Control": "no-store",
  });
  res.end(encoded);
}

async function readJsonBody(req, limit = 2 * 1024 * 1024) {
  const chunks = [];
  let size = 0;
  for await (const chunk of req) {
    size += chunk.length;
    if (size > limit) throw new Error("request body is too large");
    chunks.push(chunk);
  }
  const text = Buffer.concat(chunks).toString("utf8");
  return text ? JSON.parse(text) : {};
}

export function summarizeValue(value, depth = 0) {
  if (value === null) return null;
  if (value === undefined) return { type: "undefined" };
  if (depth > 2) return { type: typeof value };
  if (Buffer.isBuffer(value) || value instanceof Uint8Array) {
    return { type: "binary", length: value.byteLength };
  }
  if (Array.isArray(value)) {
    return {
      type: "array",
      length: value.length,
      items: value.slice(0, 4).map((item) => summarizeValue(item, depth + 1)),
    };
  }
  if (typeof value === "object") {
    return {
      type: "object",
      keys: Object.keys(value)
        .slice(0, 40)
        .map((key) => ({
          key,
          value: SENSITIVE_KEY.test(key)
            ? "[REDACTED]"
            : summarizeValue(value[key], depth + 1),
        })),
    };
  }
  if (typeof value === "string") return { type: "string", length: value.length };
  if (typeof value === "number" || typeof value === "boolean") {
    return { type: typeof value, value };
  }
  return { type: typeof value };
}

function discoverMethods(value) {
  const methods = new Set();
  let cursor = value;
  for (let depth = 0; cursor && depth < 6; depth += 1) {
    for (const key of Reflect.ownKeys(cursor)) {
      if (typeof key !== "string" || key === "constructor") continue;
      try {
        if (typeof value[key] === "function") methods.add(key);
      } catch {
        // Native getters may throw during discovery.
      }
    }
    cursor = Object.getPrototypeOf(cursor);
  }
  return [...methods].sort();
}

function mapValue(value, key) {
  if (!value) return null;
  if (typeof value.get === "function") return value.get(key) ?? null;
  return typeof value === "object" ? value[key] ?? null : null;
}

function firstString(...values) {
  for (const value of values) {
    if (typeof value === "string" && value.trim()) return value.trim();
  }
  return null;
}

async function lookupUserIdentity(uid) {
  let uin = null;
  let profile = null;
  const errors = [];
  try {
    const result = await kernelSession?.getUixConvertService?.().getUin([uid]);
    const resolved = mapValue(result?.uinInfo, uid);
    if (resolved !== null && String(resolved) !== "0") uin = String(resolved);
  } catch (error) {
    errors.push(`uin: ${error?.message ?? String(error)}`);
  }
  try {
    const profiles = await kernelCore?.eventWrapper?.callNoListenerEvent?.(
      "NodeIKernelProfileService/getCoreAndBaseInfo",
      "nodeStore",
      [uid],
    );
    profile = mapValue(profiles, uid);
    const profileUin = profile?.uin ?? profile?.coreInfo?.uin;
    if (!uin && profileUin !== null && profileUin !== undefined && String(profileUin) !== "0") {
      uin = String(profileUin);
    }
  } catch (error) {
    errors.push(`profile: ${error?.message ?? String(error)}`);
  }
  const name = firstString(
    profile?.remark,
    profile?.displayName,
    profile?.nick,
    profile?.nickname,
    profile?.coreInfo?.remark,
    profile?.coreInfo?.nick,
    profile?.simpleInfo?.coreInfo?.nick,
  );
  if (uin || name) {
    identityCache.set(uid, { uid, uin, name });
  }
  return { uid, uin, name, errors };
}

async function resolveCallerIdentity(uid, inviteAt) {
  const { uin, name, errors } = await lookupUserIdentity(uid);
  if (state.call.inviteAt !== inviteAt || state.call.callerUid !== uid) return;
  state.call = {
    ...state.call,
    callerUin: uin,
    callerName: name,
    identityResolvedAt: new Date().toISOString(),
    identityError: uin ? null : errors.join("; ") || "caller identity lookup returned empty",
  };
}

async function resolveParticipantIdentity(uid, inviteAt) {
  const cached = identityCache.get(uid);
  const resolved = cached ?? (await lookupUserIdentity(uid));
  if (state.call.inviteAt !== inviteAt) return;
  state.call = {
    ...state.call,
    participants: state.call.participants.map((item) =>
      item.uid === uid
        ? {
            ...item,
            uin: resolved.uin ?? item.uin,
            name: resolved.name ?? item.name,
          }
        : item,
    ),
    ...(state.call.activeSpeakerUid === uid
      ? {
          activeSpeakerUin: resolved.uin ?? state.call.activeSpeakerUin,
          activeSpeakerName: resolved.name ?? state.call.activeSpeakerName,
        }
      : {}),
  };
}

async function resolveGroupName(groupId, inviteAt) {
  if (!groupId || state.call.groupName) return;
  try {
    const groupService = kernelSession?.getGroupService?.();
    const detail =
      (await groupService?.getGroupDetailInfo?.(String(groupId), 0)) ??
      (await kernelCore?.eventWrapper?.callNoListenerEvent?.(
        "NodeIKernelGroupService/getGroupDetailInfo",
        String(groupId),
        0,
      ));
    const groupName = firstString(
      detail?.groupName,
      detail?.detail?.groupName,
      detail?.result?.groupName,
    );
    if (groupName && state.call.inviteAt === inviteAt && state.call.groupId === String(groupId)) {
      state.call = { ...state.call, groupName };
    }
  } catch {
    // Group detail lookup is best-effort.
  }
}

export function shouldAutoAcceptGroupInvite(groupId, policy = groupPolicy) {
  const normalizedGroupId = String(groupId ?? "").trim();
  if (!normalizedGroupId || !policy?.autoAcceptInvites) return false;
  const allowed = Array.isArray(policy.allowedGroups) ? policy.allowedGroups : [];
  return allowed.includes("*") || allowed.includes(normalizedGroupId);
}

export function buildAcceptParams(invite) {
  if (!Array.isArray(invite) || invite.length < 12) {
    throw new Error("AVSDK invite callback is incomplete");
  }
  // Verified against QQ Linux AVSDK. invite[2] contains this account, while
  // the native Accept session key uses the inviter at invite[1] (1v1 & group).
  const params = [
    invite[0],
    invite[1],
    [invite[1]],
    invite[3],
    invite[4],
    Boolean(invite[10]),
    typeof invite[11] === "string" ? invite[11] : "",
  ];
  const valid =
    typeof params[0] === "number" &&
    typeof params[1] === "string" &&
    Array.isArray(params[2]) &&
    params[2].every((item) => typeof item === "string") &&
    typeof params[3] === "number" &&
    typeof params[4] === "string" &&
    typeof params[5] === "boolean" &&
    typeof params[6] === "string";
  if (!valid) throw new Error("AVSDK invite does not match the native Accept signature");
  return params;
}

export function buildGroupJoinParams({
  groupId,
  selfUid = "",
  businessType = 0,
  subBusinessType = 0,
  inviteUids = [],
  useNtrtcDsp = true,
  denoiseModel = "",
} = {}) {
  const normalizedGroupId = String(groupId ?? "").trim();
  if (!GROUP_ID_PATTERN.test(normalizedGroupId)) {
    throw new Error("groupId must be a 5-15 digit QQ group number");
  }
  const normalizedInvites = Array.isArray(inviteUids)
    ? inviteUids.map((uid) => String(uid ?? "").trim()).filter(Boolean)
    : [];
  const payload = {
    scene_id: SCENE_GROUP,
    self_uid: String(selfUid ?? "").trim(),
    relation_id: normalizedGroupId,
    business_type: Number.isInteger(businessType) ? businessType : 0,
    sub_business_type: Number.isInteger(subBusinessType) ? subBusinessType : 0,
    invite_count: normalizedInvites.length,
    invite_uids: normalizedInvites,
    invite_reason: 0,
    invite_original: 0,
    use_ntrtc_dsp: Boolean(useNtrtcDsp),
    ntrtc_ai_denoise_update_model: String(denoiseModel ?? ""),
  };
  return [JSON.stringify(payload)];
}

export function buildLeaveParams(call) {
  const isGroup =
    call?.callType === "group" ||
    Number(call?.sceneId) === SCENE_GROUP ||
    Boolean(call?.groupId);
  if (isGroup) {
    return { command: CMD_QUIT, params: [SCENE_GROUP, 0] };
  }
  return {
    command: CMD_CLOSE,
    params: [SCENE_PRIVATE, String(call?.callerUid ?? ""), 0],
  };
}

export function buildGetRoomInfoParams(groupId) {
  const normalizedGroupId = String(groupId ?? "").trim();
  if (!GROUP_ID_PATTERN.test(normalizedGroupId)) {
    throw new Error("groupId must be a 5-15 digit QQ group number");
  }
  return [SCENE_GROUP, normalizedGroupId];
}

export function buildMicParams(open, notifyServer = true) {
  return {
    command: open ? CMD_OPEN_MIC : CMD_CLOSE_MIC,
    params: [notifyServer ? 1 : 0],
  };
}

function invokeAVHost(command, params, retries = 2) {
  return new Promise((resolve, reject) => {
    const encoded = Buffer.from(JSON.stringify({ command, params }));
    const request = http.request(
      {
        host: settings.avHost,
        port: settings.avPort,
        path: "/v1/invoke",
        method: "POST",
        headers: {
          Authorization: `Bearer ${controlToken}`,
          "Content-Type": "application/json",
          "Content-Length": encoded.byteLength,
        },
        timeout: 3000,
      },
      (response) => {
        response.resume();
        response.on("end", () => {
          if (response.statusCode >= 200 && response.statusCode < 300) resolve();
          else reject(new Error(`AV host returned HTTP ${response.statusCode}`));
        });
      },
    );
    request.on("timeout", () => request.destroy(new Error("AV host timeout")));
    request.on("error", (error) => {
      if (retries > 0) {
        setTimeout(() => invokeAVHost(command, params, retries - 1).then(resolve, reject), 250);
      } else reject(error);
    });
    request.end(encoded);
  });
}

function isGroupInvite(invite) {
  return Array.isArray(invite) && Number(invite[0]) === SCENE_GROUP;
}

function canAutoAcceptInvite(invite) {
  if (!Array.isArray(invite)) return false;
  if (!isGroupInvite(invite)) return true;
  return shouldAutoAcceptGroupInvite(invite[4], groupPolicy);
}

async function acceptActiveInvite() {
  if (!Array.isArray(activeSDKInvite) || state.call.phase === "ended") return;
  const inviteAt = state.call.inviteAt;
  if (!inviteAt || state.avHost.autoAcceptInviteAt === inviteAt) return;
  state.avHost.autoAcceptInviteAt = inviteAt;
  state.avHost.autoAcceptAttemptedAt = new Date().toISOString();
  state.call.phase = "accepting";
  await invokeAVHost(CMD_ACCEPT, buildAcceptParams(activeSDKInvite));
  state.avHost.autoAcceptPostedAt = new Date().toISOString();
}

function scheduleOpenMic(delayMs = 250) {
  if (openMicTimer) clearTimeout(openMicTimer);
  openMicTimer = setTimeout(() => {
    openMicTimer = null;
    if (state.call.phase !== "connected" || state.call.callType !== "group") return;
    const { command, params } = buildMicParams(true, true);
    void invokeAVHost(command, params).then(
      () => {
        state.call.micOpen = true;
      },
      (error) => {
        state.avHost.lastError = `auto open mic failed: ${error?.message ?? String(error)}`;
        logger?.warn(`[MaiBotQQCall] ${state.avHost.lastError}`);
      },
    );
  }, delayMs);
  openMicTimer.unref?.();
}

function scheduleAccept(delayMs) {
  if (acceptTimer) clearTimeout(acceptTimer);
  acceptTimer = setTimeout(() => {
    acceptTimer = null;
    void acceptActiveInvite().catch((error) => {
      state.call.phase = "ringing";
      state.avHost.lastError = `native auto-accept failed: ${error?.message ?? String(error)}`;
      logger?.warn(`[MaiBotQQCall] ${state.avHost.lastError}`);
    });
  }, delayMs);
  acceptTimer.unref?.();
}

function forwardKernelAction(name, args) {
  let actionType = null;
  let payload = null;
  const lower = name.toLowerCase();
  if (lower === "oninviteactiontoavsdk") {
    actionType = args[1];
    payload = args[2];
  } else if (lower === "onactiontoavsdk" || lower === "ongroupvideoactiontoavsdk") {
    actionType = args[0];
    payload = args[1];
  }
  if (typeof actionType !== "number" || typeof payload !== "string") return;
  void invokeAVHost(CMD_PENETRATE, [actionType, payload]).then(
    () => {
      state.avHost.kernelActionCount += 1;
      state.avHost.lastError = null;
      if (lower === "onactiontoavsdk" && activeSDKInvite && canAutoAcceptInvite(activeSDKInvite)) {
        scheduleAccept(75);
      }
    },
    (error) => {
      state.avHost.lastError = `kernel action forward failed: ${error?.message ?? String(error)}`;
    },
  );
}

function recordEvent(name, args) {
  const now = new Date().toISOString();
  const lowerName = name.toLowerCase();
  if (lowerName === "oninviteactiontoavsdk") {
    activeSDKInvite = null;
    state.avHost.autoAcceptAttemptedAt = null;
    state.avHost.autoAcceptInviteAt = null;
    state.avHost.autoAcceptPostedAt = null;
    state.call = {
      ...idleCall(),
      phase: "ringing",
      inviteAt: now,
      inviteType: typeof args[0]?.invite_type === "number" ? args[0].invite_type : null,
    };
  } else if (lowerName === "ons2cactiontoavsdk" && typeof args[0]?.destroyReason === "number") {
    if (acceptTimer) clearTimeout(acceptTimer);
    acceptTimer = null;
    activeSDKInvite = null;
    state.call = {
      ...state.call,
      phase: "ended",
      endedAt: now,
      endReason: args[0].destroyReason,
    };
  }
  state.eventCount += 1;
  state.events.push({ name, at: now, args: args.map((arg) => summarizeValue(arg)) });
  if (state.events.length > MAX_EVENTS) state.events.shift();
  forwardKernelAction(name, args);
}

function makeListener() {
  const target = {};
  for (const name of [
    "onS2CActionToAVSDK",
    "onActionToAVSDK",
    "onAVSDKData",
    "onAVSdkCrash",
    "onReceiveInvite",
    "onInviteActionToAVSDK",
    "onGroupVideoActionToAVSDK",
    "onGroupVideoServerPushToAVSDK",
    "onGroupAudioMemNumChange",
    "onGroupVideoInviteMemberUpdate",
  ]) {
    target[name] = (...args) => recordEvent(name, args);
  }
  return new Proxy(target, {
    get(object, property, receiver) {
      if (Reflect.has(object, property)) return Reflect.get(object, property, receiver);
      if (typeof property === "string") {
        const callback = (...args) => recordEvent(property, args);
        Reflect.set(object, property, callback);
        return callback;
      }
      return Reflect.get(object, property, receiver);
    },
  });
}

function selfUidString() {
  return String(pluginContext?.core?.selfInfo?.uid ?? "").trim();
}

function markCallEnded(reason) {
  if (acceptTimer) clearTimeout(acceptTimer);
  if (openMicTimer) clearTimeout(openMicTimer);
  acceptTimer = null;
  openMicTimer = null;
  activeSDKInvite = null;
  recentSpeakerVolumes.clear();
  state.call = {
    ...state.call,
    phase: "ended",
    endedAt: new Date().toISOString(),
    endReason: reason,
    activeSpeakerUid: null,
    activeSpeakerUin: null,
    activeSpeakerName: null,
    activeSpeakerVolume: 0,
  };
}

function parseRoomInfoPayload(value) {
  if (!Array.isArray(value)) return null;
  // Native LinuxQQ libAVSDKPlugin.so emits [jsonString, ret] (or [ret, jsonString]) for cmd 20010.
  const jsonCandidate =
    typeof value[0] === "string" && value[0].trim().startsWith("{")
      ? value[0]
      : typeof value[1] === "string" && value[1].trim().startsWith("{")
        ? value[1]
        : null;
  if (jsonCandidate) {
    const result =
      typeof value[0] === "number"
        ? value[0]
        : typeof value[1] === "number"
          ? value[1]
          : 0;
    try {
      const parsed = JSON.parse(jsonCandidate);
      return {
        result,
        sceneId: Number(parsed?.scene_id ?? SCENE_GROUP),
        groupId: String(parsed?.relation_id ?? "").trim(),
        userNum: Number(parsed?.user_num ?? 0),
        userList: Array.isArray(parsed?.user_list) ? parsed.user_list : [],
        receivedAt: new Date().toISOString(),
      };
    } catch {
      // Fall through to positional parsing.
    }
  }
  const result = Number(value[0] ?? -1);
  const sceneId = Number(value[1] ?? SCENE_GROUP);
  const relationId = String(value[2] ?? "").trim();
  const userNum = Number(value[3] ?? 0);
  let userList = [];
  if (Array.isArray(value[4])) {
    userList = value[4];
  } else if (typeof value[4] === "string" && value[4].trim()) {
    try {
      const parsed = JSON.parse(value[4]);
      if (Array.isArray(parsed)) userList = parsed;
      else if (Array.isArray(parsed?.user_list)) userList = parsed.user_list;
    } catch {
      userList = [];
    }
  }
  return {
    result,
    sceneId,
    groupId: relationId,
    userNum,
    userList,
    receivedAt: new Date().toISOString(),
  };
}

const BEACON_LOG_NOISE = /(beacon_client|beaconutils|transport_mgr|uploader\.cpp|shortconn\.h)/i;

function recordAVHostOutput(command, value) {
  if (command === 20001 || command === 20041) return;
  const now = new Date().toISOString();
  if (command === 20050 || command === 120043) {
    const line = Array.isArray(value) && typeof value[0] === "string" ? value[0].trim() : "";
    if (line && !BEACON_LOG_NOISE.test(line) && !SENSITIVE_KEY.test(line)) {
      state.avHost.recentLogs.push({ at: now, command, line: line.slice(0, 300) });
      if (state.avHost.recentLogs.length > 40) state.avHost.recentLogs.shift();
    }
    return;
  }
  state.avHost.recentOutputs.push({
    at: now,
    command,
    summary: summarizeValue(value),
  });
  if (state.avHost.recentOutputs.length > 30) state.avHost.recentOutputs.shift();
}

async function handleAVSDKOutput(body) {
  const command = body?.command;
  const value = body?.value;
  if (!Number.isInteger(command)) throw new Error("invalid AVSDK output command");
  state.avHost.outputCount += 1;
  state.avHost.lastOutputCommand = command;
  recordAVHostOutput(command, value);
  if (command === 20003) {
    const detail = Array.isArray(value)
      ? value
          .map((item) => (typeof item === "string" ? item.slice(0, 160) : String(item)))
          .join(" | ")
      : String(value ?? "");
    state.avHost.lastError = `AVSDK OnError: ${detail}`;
    if (state.call.phase === "joining") {
      state.call = { ...state.call, phase: "error", endReason: detail };
    }
    logger?.warn(`[MaiBotQQCall] ${state.avHost.lastError}`);
    return;
  }
  if (command === 20005) {
    state.avHost.lastError = "AVSDK OnConnectTimeOut";
    if (state.call.phase === "joining" || state.call.phase === "accepting") {
      state.call = { ...state.call, phase: "error", endReason: "connect_timeout" };
    }
    logger?.warn("[MaiBotQQCall] AVSDK OnConnectTimeOut");
    return;
  }
  if (command === 20050 || command === 120043) {
    if (
      Array.isArray(value) &&
      typeof value[0] === "number" &&
      value[0] !== 0 &&
      state.avHost.loginPosted &&
      pluginContext
    ) {
      state.avHost.loginPosted = false;
      scheduleAVHostLogin(pluginContext, 100);
    }
    return;
  }
  // cmd=1 是 Login 的真实回执：value[0]===0 表示成功。
  if (command === CMD_LOGIN && Array.isArray(value)) {
    if (value[0] === 0) {
      state.avHost.loginPosted = true;
      state.avHost.lastError = null;
    } else if (pluginContext) {
      state.avHost.loginPosted = false;
      state.avHost.lastError = `AVSDK login failed with code ${value[0]}`;
      scheduleAVHostLogin(pluginContext, 500);
    }
  }
  if (command === 20001) {
    if (!Array.isArray(value) || typeof value[0] !== "number" || typeof value[1] !== "string") {
      throw new Error("invalid AVSDK network output");
    }
    if (value[1].length > 1024 * 1024) throw new Error("AVSDK network output is too large");
    if (!avsdkService || typeof avsdkService.setActionFromAVSDK !== "function") {
      throw new Error("setActionFromAVSDK is unavailable");
    }
    await avsdkService.setActionFromAVSDK(value[0], value[1]);
    state.avHost.networkOutputCount += 1;
  } else if (command === 20006 && Array.isArray(value)) {
    activeSDKInvite = value;
    const sceneId = typeof value[0] === "number" ? value[0] : SCENE_PRIVATE;
    const isGroup = sceneId === SCENE_GROUP;
    const callerUid = typeof value[1] === "string" ? value[1] : null;
    const groupId = isGroup && typeof value[4] === "string" ? value[4].trim() || null : null;
    const inviteAt = state.call.inviteAt || new Date().toISOString();
    state.call = {
      ...state.call,
      phase:
        state.call.phase === "idle" || state.call.phase === "ended"
          ? "ringing"
          : state.call.phase,
      inviteAt,
      callType: isGroup ? "group" : "private",
      sceneId,
      callerUid,
      callerUin: null,
      callerName: null,
      groupId,
      groupName: isGroup ? state.call.groupName : null,
    };
    state.avHost.inviteCallbackSeen = true;
    if (callerUid) void resolveCallerIdentity(callerUid, inviteAt);
    if (groupId) void resolveGroupName(groupId, inviteAt);
    if (canAutoAcceptInvite(value)) {
      scheduleAccept(500);
    }
  } else if (command === CMD_START_CALL) {
    if (Array.isArray(value) && value[0] !== 0 && state.call.phase === "joining") {
      state.call.phase = "error";
      state.avHost.lastError = `StartCall failed with code ${value[0]}`;
    }
  } else if (command === CMD_ACCEPT) {
    state.avHost.acceptOutputAt = new Date().toISOString();
    state.call.phase = Array.isArray(value) && value[0] === 0 ? "accepted" : "ringing";
  } else if (command === 20004) {
    state.avHost.enterRoomOutputAt = new Date().toISOString();
    const ok = Array.isArray(value) && value[0] === 0;
    const sceneId =
      Array.isArray(value) && typeof value[1] === "number" ? value[1] : state.call.sceneId;
    const relationId =
      Array.isArray(value) && value[2] !== undefined && value[2] !== null
        ? String(value[2]).trim()
        : "";
    if (ok) {
      const isGroup = sceneId === SCENE_GROUP || state.call.callType === "group";
      const resolvedGroupId = isGroup
        ? state.call.groupId || (relationId && relationId !== "0" ? relationId : null)
        : null;
      state.call = {
        ...state.call,
        phase: "connected",
        callType: isGroup ? "group" : "private",
        sceneId: sceneId ?? (isGroup ? SCENE_GROUP : SCENE_PRIVATE),
        inviteAt: state.call.inviteAt || new Date().toISOString(),
        groupId: resolvedGroupId,
      };
      if (isGroup && resolvedGroupId && !state.call.groupName) {
        void resolveGroupName(resolvedGroupId, state.call.inviteAt);
      }
      if (isGroup && groupPolicy.autoOpenMic) {
        scheduleOpenMic(250);
      }
    } else {
      state.call.phase = state.call.phase === "joining" ? "error" : "ringing";
    }
  } else if (command === 20008 && Array.isArray(value)) {
    const uid = typeof value[0] === "string" ? value[0].trim() : "";
    if (uid && uid !== selfUidString()) {
      const existing = state.call.participants.find((item) => item.uid === uid);
      if (!existing) {
        const cached = identityCache.get(uid);
        state.call = {
          ...state.call,
          participants: [
            ...state.call.participants,
            {
              uid,
              uin: cached?.uin ?? null,
              name: cached?.name ?? null,
              audioAvailable: false,
            },
          ],
        };
        if (!cached) void resolveParticipantIdentity(uid, state.call.inviteAt);
      }
    }
  } else if (command === 20009 && Array.isArray(value)) {
    const uid = typeof value[0] === "string" ? value[0].trim() : "";
    if (uid) {
      state.call = {
        ...state.call,
        participants: state.call.participants.filter((item) => item.uid !== uid),
        ...(state.call.activeSpeakerUid === uid
          ? {
              activeSpeakerUid: null,
              activeSpeakerUin: null,
              activeSpeakerName: null,
              activeSpeakerVolume: 0,
            }
          : {}),
      };
    }
  } else if (command === 20010 && Array.isArray(value)) {
    const info = parseRoomInfoPayload(value);
    state.avHost.lastRoomInfo = info;
    const key = info?.groupId || "*";
    const waiters = pendingRoomInfoWaiters.get(key) ?? pendingRoomInfoWaiters.get("*");
    if (waiters) {
      pendingRoomInfoWaiters.delete(key);
      for (const resolve of waiters) resolve(info);
    }
  } else if (command === 20011 || command === 20022) {
    const reason =
      command === 20011
        ? "room_destroyed"
        : Array.isArray(value) && value[0] !== undefined
          ? value[0]
          : "chat_closed";
    if (state.call.phase !== "idle" && state.call.phase !== "ended") {
      markCallEnded(reason);
    }
  } else if (command === 20037 && Array.isArray(value)) {
    const uid = typeof value[0] === "string" ? value[0].trim() : "";
    const available = Boolean(value[1]);
    if (uid && uid !== selfUidString()) {
      const exists = state.call.participants.some((item) => item.uid === uid);
      if (exists) {
        state.call = {
          ...state.call,
          participants: state.call.participants.map((item) =>
            item.uid === uid ? { ...item, audioAvailable: available } : item,
          ),
        };
      } else {
        const cached = identityCache.get(uid);
        state.call = {
          ...state.call,
          participants: [
            ...state.call.participants,
            {
              uid,
              uin: cached?.uin ?? null,
              name: cached?.name ?? null,
              audioAvailable: available,
            },
          ],
        };
        if (!cached) void resolveParticipantIdentity(uid, state.call.inviteAt);
      }
    }
  } else if (command === 20041 && Array.isArray(value)) {
    const uid = typeof value[0] === "string" ? value[0].trim() : "";
    const volume = Number(value[1] ?? 0);
    if (uid && uid !== selfUidString() && Number.isFinite(volume) && volume > 0) {
      const nowMs = Date.now();
      recentSpeakerVolumes.set(uid, { volume, atMs: nowMs });
      for (const [entryUid, entry] of recentSpeakerVolumes.entries()) {
        if (nowMs - entry.atMs > 550) {
          recentSpeakerVolumes.delete(entryUid);
        }
      }
      let bestUid = uid;
      let bestVolume = volume;
      let bestAtMs = nowMs;
      for (const [entryUid, entry] of recentSpeakerVolumes.entries()) {
        if (
          entry.volume > bestVolume ||
          (entry.volume === bestVolume && entry.atMs > bestAtMs)
        ) {
          bestUid = entryUid;
          bestVolume = entry.volume;
          bestAtMs = entry.atMs;
        }
      }
      const participant = state.call.participants.find((item) => item.uid === bestUid);
      const cached = identityCache.get(bestUid);
      state.call = {
        ...state.call,
        activeSpeakerUid: bestUid,
        activeSpeakerUin: participant?.uin ?? cached?.uin ?? null,
        activeSpeakerName: participant?.name ?? cached?.name ?? null,
        activeSpeakerVolume: bestVolume,
        activeSpeakerAt: new Date(bestAtMs).toISOString(),
      };
      if (!participant && !cached) {
        void resolveParticipantIdentity(bestUid, state.call.inviteAt);
      }
    }
  }
  state.avHost.lastError = null;
}

async function joinGroupCall(body) {
  const groupId = String(body?.groupId ?? "").trim();
  if (!GROUP_ID_PATTERN.test(groupId)) {
    throw new Error("groupId must be a 5-15 digit QQ group number");
  }
  const activePhases = new Set(["joining", "ringing", "accepting", "accepted", "connected"]);
  if (
    activePhases.has(state.call.phase) &&
    state.call.callType === "group" &&
    state.call.groupId === groupId &&
    state.call.phase !== "ringing"
  ) {
    return state.call;
  }
  if (
    activePhases.has(state.call.phase) &&
    !(state.call.callType === "group" && state.call.groupId === groupId)
  ) {
    const error = new Error(`another call is already active (phase=${state.call.phase})`);
    error.statusCode = 409;
    throw error;
  }

  if (typeof body?.autoOpenMic === "boolean") {
    groupPolicy = { ...groupPolicy, autoOpenMic: body.autoOpenMic };
  }

  const groupName = firstString(body?.groupName, state.call.groupName);
  if (
    Array.isArray(activeSDKInvite) &&
    isGroupInvite(activeSDKInvite) &&
    String(activeSDKInvite[4] ?? "").trim() === groupId &&
    state.call.phase === "ringing"
  ) {
    state.call = {
      ...state.call,
      callType: "group",
      sceneId: SCENE_GROUP,
      groupId,
      groupName,
    };
    await acceptActiveInvite();
    return state.call;
  }

  const now = new Date().toISOString();
  if (acceptTimer) clearTimeout(acceptTimer);
  if (openMicTimer) clearTimeout(openMicTimer);
  acceptTimer = null;
  openMicTimer = null;
  activeSDKInvite = null;
  state.avHost.autoAcceptAttemptedAt = null;
  state.avHost.autoAcceptInviteAt = null;
  state.avHost.autoAcceptPostedAt = null;

  const params = buildGroupJoinParams({
    groupId,
    selfUid: selfUidString(),
    businessType: Number.isInteger(body?.businessType) ? body.businessType : 0,
    subBusinessType: Number.isInteger(body?.subBusinessType) ? body.subBusinessType : 0,
    inviteUids: Array.isArray(body?.inviteUids) ? body.inviteUids : [],
    useNtrtcDsp: body?.useNtrtcDsp !== undefined ? Boolean(body.useNtrtcDsp) : true,
    denoiseModel: typeof body?.denoiseModel === "string" ? body.denoiseModel : "",
  });

  state.call = {
    ...idleCall(),
    phase: "joining",
    callType: "group",
    sceneId: SCENE_GROUP,
    inviteAt: now,
    groupId,
    groupName,
  };
  await invokeAVHost(CMD_START_CALL, params);
  if (!groupName) void resolveGroupName(groupId, now);
  return state.call;
}

async function leaveCurrentCall() {
  if (state.call.phase === "idle" || state.call.phase === "ended") {
    return { left: false, call: state.call };
  }
  const { command, params } = buildLeaveParams(state.call);
  await invokeAVHost(command, params);
  markCallEnded("local_leave");
  return { left: true, call: state.call };
}

async function queryGroupRoomInfo(body) {
  const groupId = String(body?.groupId ?? "").trim();
  const params = buildGetRoomInfoParams(groupId);
  const timeoutMs = Math.min(Math.max(Number(body?.timeoutMs) || 3000, 200), 10000);
  const infoPromise = new Promise((resolve) => {
    const waiters = pendingRoomInfoWaiters.get(groupId) ?? [];
    waiters.push(resolve);
    pendingRoomInfoWaiters.set(groupId, waiters);
    const timer = setTimeout(() => {
      const current = pendingRoomInfoWaiters.get(groupId);
      if (current) {
        const remaining = current.filter((fn) => fn !== resolve);
        if (remaining.length > 0) pendingRoomInfoWaiters.set(groupId, remaining);
        else pendingRoomInfoWaiters.delete(groupId);
      }
      resolve(null);
    }, timeoutMs);
    timer.unref?.();
  });
  await invokeAVHost(CMD_GET_ROOM_INFO, params);
  const info = await infoPromise;
  return info ?? { groupId, sceneId: SCENE_GROUP, timedOut: true };
}

async function setCallMic(body) {
  if (typeof body?.open !== "boolean") {
    throw new Error("open must be a boolean");
  }
  const { command, params } = buildMicParams(body.open, body?.notifyServer !== false);
  await invokeAVHost(command, params);
  state.call = { ...state.call, micOpen: body.open };
  return { micOpen: body.open };
}

function updateGroupPolicy(body) {
  groupPolicy = {
    autoAcceptInvites:
      typeof body?.autoAcceptInvites === "boolean"
        ? body.autoAcceptInvites
        : groupPolicy.autoAcceptInvites,
    allowedGroups:
      body?.allowedGroups !== undefined
        ? normalizeGroupList(body.allowedGroups)
        : groupPolicy.allowedGroups,
    autoOpenMic:
      typeof body?.autoOpenMic === "boolean" ? body.autoOpenMic : groupPolicy.autoOpenMic,
  };
  return groupPolicy;
}

function publicStatus() {
  return {
    version: "0.3.4",
    startedAt: state.startedAt,
    listenerRegistered: state.listenerRegistered,
    listenerError: state.listenerError,
    serviceAvailable: state.serviceAvailable,
    serviceNull: state.serviceNull,
    serviceMethods: state.serviceMethods,
    groupPolicy,
    avHost: state.avHost,
    call: state.call,
    eventCount: state.eventCount,
    recentEvents: state.events.slice(-10),
  };
}

async function startControlServer() {
  settings = parseBridgeSettings();
  groupPolicy = {
    autoAcceptInvites: settings.groupAutoAcceptInvites,
    allowedGroups: [...settings.groupAllowedGroups],
    autoOpenMic: settings.groupAutoOpenMic,
  };
  controlToken = loadControlToken(settings);
  controlServer = http.createServer(async (req, res) => {
    const url = new URL(req.url ?? "/", `http://${settings.controlHost}:${settings.controlPort}`);
    if (req.method === "GET" && url.pathname === "/healthz") {
      return sendJson(res, 200, { ok: true });
    }
    if (!hasValidControlToken(req, controlToken)) {
      return sendJson(res, 401, { code: -1, message: "Unauthorized" });
    }
    if (req.method === "GET" && url.pathname === "/v1/status") {
      return sendJson(res, 200, { code: 0, data: publicStatus() });
    }
    if (req.method === "GET" && url.pathname === "/v1/calls/current") {
      return sendJson(res, 200, { code: 0, data: state.call });
    }
    if (req.method === "POST" && url.pathname === "/v1/calls/group/join") {
      try {
        const call = await joinGroupCall(await readJsonBody(req));
        return sendJson(res, 200, { code: 0, data: call });
      } catch (error) {
        const statusCode = Number.isInteger(error?.statusCode) ? error.statusCode : 400;
        state.avHost.lastError = error?.message ?? String(error);
        return sendJson(res, statusCode, { code: -1, message: state.avHost.lastError });
      }
    }
    if (
      req.method === "POST" &&
      (url.pathname === "/v1/calls/group/leave" || url.pathname === "/v1/calls/leave")
    ) {
      try {
        const result = await leaveCurrentCall();
        return sendJson(res, 200, { code: 0, data: result.call, left: result.left });
      } catch (error) {
        state.avHost.lastError = error?.message ?? String(error);
        return sendJson(res, 500, { code: -1, message: state.avHost.lastError });
      }
    }
    if (req.method === "POST" && url.pathname === "/v1/calls/group/info") {
      try {
        const info = await queryGroupRoomInfo(await readJsonBody(req));
        return sendJson(res, 200, { code: 0, data: info });
      } catch (error) {
        state.avHost.lastError = error?.message ?? String(error);
        return sendJson(res, 400, { code: -1, message: state.avHost.lastError });
      }
    }
    if (req.method === "POST" && url.pathname === "/v1/calls/mic") {
      try {
        const result = await setCallMic(await readJsonBody(req));
        return sendJson(res, 200, { code: 0, data: result });
      } catch (error) {
        state.avHost.lastError = error?.message ?? String(error);
        return sendJson(res, 400, { code: -1, message: state.avHost.lastError });
      }
    }
    if (req.method === "POST" && url.pathname === "/v1/config/group-policy") {
      try {
        const updated = updateGroupPolicy(await readJsonBody(req));
        return sendJson(res, 200, { code: 0, data: updated });
      } catch (error) {
        return sendJson(res, 400, { code: -1, message: error?.message ?? String(error) });
      }
    }
    if (req.method === "POST" && url.pathname === "/v1/avsdk/output") {
      try {
        await handleAVSDKOutput(await readJsonBody(req));
        return sendJson(res, 200, { code: 0, message: "accepted" });
      } catch (error) {
        state.avHost.lastError = error?.message ?? String(error);
        return sendJson(res, 400, { code: -1, message: "invalid AVSDK output" });
      }
    }
    return sendJson(res, 404, { code: -1, message: "Not Found" });
  });
  controlServer.on("clientError", (_error, socket) => socket.destroy());
  await new Promise((resolve, reject) => {
    controlServer.once("error", reject);
    controlServer.listen(settings.controlPort, settings.controlHost, resolve);
  });
}

function scheduleAVHostLogin(ctx, delayMs = 500) {
  if (loginTimer) clearTimeout(loginTimer);
  loginTimer = setTimeout(async () => {
    try {
      const session = ctx.core?.context?.session;
      const selfUid = String(ctx.core?.selfInfo?.uid ?? "");
      const selfUin = String(ctx.core?.selfInfo?.uin ?? "");
      const accountPath = String(
        session?.getAccountPath?.(Number.parseInt(selfUin, 10)) || ctx.core?.dataPath || "",
      );
      if (!selfUid || !selfUin || !accountPath) throw new Error("QQ identity is unavailable");
      // Pass empty replace_uid so QRTCService::Login uses the NT selfUid
      // (required for MAV group calls where SsoEnterRoom/SsoCreateRoom binds
      // selfUid -> tinyId; overriding replace_uid with selfUin causes tinyId=0
      // and RetCode=-12 server_validation_failed on GetInRoomReq).
      await invokeAVHost(CMD_LOGIN, [selfUid, selfUin, "", accountPath, ""]);
      state.avHost.loginPosted = true;
      state.avHost.lastError = null;
    } catch (error) {
      state.avHost.lastError = `AV host login failed: ${error?.message ?? String(error)}`;
      scheduleAVHostLogin(ctx, Math.min(delayMs * 2, 5000));
    }
  }, delayMs);
  loginTimer.unref?.();
}

export const plugin_init = async (ctx) => {
  pluginContext = ctx;
  logger = ctx.logger;
  kernelCore = ctx.core ?? null;
  kernelSession = ctx.core?.context?.session ?? null;
  Object.assign(state, {
    startedAt: new Date().toISOString(),
    listenerRegistered: false,
    listenerError: null,
    serviceAvailable: false,
    serviceNull: null,
    serviceMethods: [],
    eventCount: 0,
    events: [],
    avHost: idleAVHost(),
    call: idleCall(),
  });
  try {
    avsdkService = kernelSession?.getAVSDKService?.() ?? null;
    state.serviceAvailable = Boolean(avsdkService);
    state.serviceMethods = avsdkService ? discoverMethods(avsdkService) : [];
    state.serviceNull = avsdkService?.isNull ? Boolean(avsdkService.isNull()) : null;
    if (avsdkService?.addKernelAVSDKListener) {
      listener = makeListener();
      listenerId = avsdkService.addKernelAVSDKListener(listener);
      state.listenerRegistered = true;
    }
    await startControlServer();
    scheduleAVHostLogin(ctx);
    logger.info(
      `[MaiBotQQCall] bridge listening on ${settings.controlHost}:${settings.controlPort}`,
    );
  } catch (error) {
    state.listenerError = error?.message ?? String(error);
    logger.error(`[MaiBotQQCall] bridge startup failed: ${state.listenerError}`);
  }
  ctx.router.get("/maibot-qq-call/status", (_req, res) => {
    res.json({ code: 0, data: publicStatus() });
  });
};

export const plugin_cleanup = async () => {
  pluginContext = null;
  if (loginTimer) clearTimeout(loginTimer);
  if (acceptTimer) clearTimeout(acceptTimer);
  if (openMicTimer) clearTimeout(openMicTimer);
  loginTimer = null;
  acceptTimer = null;
  openMicTimer = null;
  identityCache.clear();
  for (const waiters of pendingRoomInfoWaiters.values()) {
    for (const resolve of waiters) resolve(null);
  }
  pendingRoomInfoWaiters.clear();
  groupPolicy = defaultGroupPolicy();
  if (controlServer) {
    await new Promise((resolve) => controlServer.close(resolve));
    controlServer = null;
  }
  if (avsdkService && listenerId !== null && avsdkService.removeKernelAVSDKListener) {
    try {
      avsdkService.removeKernelAVSDKListener(listenerId);
    } catch (error) {
      logger?.warn(`[MaiBotQQCall] listener cleanup failed: ${error?.message ?? String(error)}`);
    }
  }
  settings = null;
  controlToken = null;
  avsdkService = null;
  kernelCore = null;
  kernelSession = null;
  listener = null;
  listenerId = null;
  activeSDKInvite = null;
  state.listenerRegistered = false;
};

export const plugin_get_config = async () => ({
  controlHost: settings?.controlHost ?? "127.0.0.1",
  controlPort: settings?.controlPort ?? 6110,
  avHost: settings?.avHost ?? "127.0.0.1",
  avPort: settings?.avPort ?? 6111,
});

export const plugin_config_ui = [];
