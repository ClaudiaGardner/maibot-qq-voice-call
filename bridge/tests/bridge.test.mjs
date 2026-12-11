import assert from "node:assert/strict";
import fs from "node:fs";
import http from "node:http";
import os from "node:os";
import path from "node:path";
import net from "node:net";
import test from "node:test";

import {
  CMD_CLOSE,
  CMD_CLOSE_MIC,
  CMD_OPEN_MIC,
  CMD_QUIT,
  CMD_START_CALL,
  SCENE_GROUP,
  buildAcceptParams,
  buildGetRoomInfoParams,
  buildGroupJoinParams,
  buildLeaveParams,
  buildMicParams,
  parseBridgeSettings,
  plugin_cleanup,
  plugin_init,
  shouldAutoAcceptGroupInvite,
  summarizeValue,
} from "../napcat-plugin/index.mjs";

test("verified native Accept mapping uses the inviter as the session key", () => {
  const invite = [
    1,
    "inviter-uid",
    ["bot-uid"],
    3,
    "relation-id",
    5,
    6,
    7,
    8,
    9,
    1,
    "denoise-model",
  ];
  assert.deepEqual(buildAcceptParams(invite), [
    1,
    "inviter-uid",
    ["inviter-uid"],
    3,
    "relation-id",
    true,
    "denoise-model",
  ]);
});

test("invalid invite shape is rejected before invoking AVSDK", () => {
  assert.throws(() => buildAcceptParams([1, "uid"]), /incomplete/);
  const invite = Array(12).fill(null);
  assert.throws(() => buildAcceptParams(invite), /native Accept signature/);
});

test("diagnostic summaries redact sensitive fields and omit string contents", () => {
  const summary = summarizeValue({
    accessToken: "do-not-log-this",
    callerName: "Alice",
    nested: { cookie: "also-secret" },
  });
  const serialized = JSON.stringify(summary);
  assert.doesNotMatch(serialized, /do-not-log-this|also-secret|Alice/);
  assert.equal(summary.keys.find((item) => item.key === "accessToken").value, "[REDACTED]");
});

test("bridge settings load generated config and allow environment port overrides", () => {
  const tempDir = fs.mkdtempSync(path.join(os.tmpdir(), "maibot-qq-call-"));
  try {
    fs.writeFileSync(
      path.join(tempDir, "bridge-config.json"),
      JSON.stringify({
        controlHost: "127.0.0.1",
        controlPort: 6110,
        avHost: "localhost",
        avPort: 6111,
        tokenFile: "/run/private/token",
      }),
    );
    const settings = parseBridgeSettings(
      { MAIBOT_QQ_CALL_BRIDGE_PORT: "6210" },
      tempDir,
    );
    assert.equal(settings.controlPort, 6210);
    assert.equal(settings.avHost, "localhost");
    assert.equal(settings.tokenFile, "/run/private/token");
    assert.equal(settings.token, "");
  } finally {
    fs.rmSync(tempDir, { recursive: true, force: true });
  }
});

test("bridge refuses non-loopback endpoints", () => {
  assert.throws(
    () => parseBridgeSettings({ MAIBOT_QQ_CALL_BRIDGE_HOST: "0.0.0.0" }, os.tmpdir()),
    /loopback/,
  );
});

async function unusedLoopbackPort() {
  const server = net.createServer();
  await new Promise((resolve, reject) => {
    server.once("error", reject);
    server.listen(0, "127.0.0.1", resolve);
  });
  const address = server.address();
  const selectedPort = address.port;
  await new Promise((resolve) => server.close(resolve));
  return selectedPort;
}

test("NapCat lifecycle exposes only authenticated call state", async () => {
  const controlPort = await unusedLoopbackPort();
  const avPort = await unusedLoopbackPort();
  const previous = {
    token: process.env.MAIBOT_QQ_CALL_BRIDGE_TOKEN,
    tokenFile: process.env.MAIBOT_QQ_CALL_BRIDGE_TOKEN_FILE,
    controlPort: process.env.MAIBOT_QQ_CALL_BRIDGE_PORT,
    avPort: process.env.MAIBOT_QQ_CALL_AV_HOST_PORT,
  };
  const token = "test-token-that-is-longer-than-thirty-two-bytes";
  process.env.MAIBOT_QQ_CALL_BRIDGE_TOKEN = token;
  delete process.env.MAIBOT_QQ_CALL_BRIDGE_TOKEN_FILE;
  process.env.MAIBOT_QQ_CALL_BRIDGE_PORT = String(controlPort);
  process.env.MAIBOT_QQ_CALL_AV_HOST_PORT = String(avPort);

  let registeredListener = null;
  const service = {
    isNull: () => false,
    addKernelAVSDKListener(value) {
      registeredListener = value;
      return 7;
    },
    removeKernelAVSDKListener(id) {
      assert.equal(id, 7);
      registeredListener = null;
    },
  };
  const context = {
    logger: { info() {}, warn() {}, error() {} },
    router: { get() {} },
    core: {
      selfInfo: {},
      context: { session: { getAVSDKService: () => service } },
    },
  };

  try {
    await plugin_init(context);
    assert.ok(registeredListener);
    const baseUrl = `http://127.0.0.1:${controlPort}`;
    const health = await fetch(`${baseUrl}/healthz`);
    assert.equal(health.status, 200);
    const unauthorized = await fetch(`${baseUrl}/v1/calls/current`);
    assert.equal(unauthorized.status, 401);
    const authorized = await fetch(`${baseUrl}/v1/calls/current`, {
      headers: { Authorization: `Bearer ${token}` },
    });
    assert.equal(authorized.status, 200);
    const payload = await authorized.json();
    assert.equal(payload.data.phase, "idle");
  } finally {
    await plugin_cleanup();
    for (const [key, value] of Object.entries(previous)) {
      const envName = {
        token: "MAIBOT_QQ_CALL_BRIDGE_TOKEN",
        tokenFile: "MAIBOT_QQ_CALL_BRIDGE_TOKEN_FILE",
        controlPort: "MAIBOT_QQ_CALL_BRIDGE_PORT",
        avPort: "MAIBOT_QQ_CALL_AV_HOST_PORT",
      }[key];
      if (value === undefined) delete process.env[envName];
      else process.env[envName] = value;
    }
  }
  assert.equal(registeredListener, null);
});

test("group join, leave, room-info, mic, and policy builders match native AVSDK signatures", () => {
  const [rawJson] = buildGroupJoinParams({
    groupId: "123456789",
    selfUid: "u_self",
    inviteUids: ["u_friend"],
  });
  const parsed = JSON.parse(rawJson);
  assert.equal(parsed.scene_id, SCENE_GROUP);
  assert.equal(parsed.relation_id, "123456789");
  assert.equal(parsed.self_uid, "u_self");
  assert.equal(parsed.invite_count, 1);
  assert.deepEqual(parsed.invite_uids, ["u_friend"]);

  assert.throws(() => buildGroupJoinParams({ groupId: "not-a-group" }), /QQ group number/);
  assert.deepEqual(buildLeaveParams({ callType: "group", sceneId: SCENE_GROUP }), {
    command: CMD_QUIT,
    params: [SCENE_GROUP, 0],
  });
  assert.deepEqual(buildLeaveParams({ callType: "private", callerUid: "u_peer" }), {
    command: CMD_CLOSE,
    params: [1, "u_peer", 0],
  });
  assert.deepEqual(buildGetRoomInfoParams("123456789"), [SCENE_GROUP, "123456789"]);
  assert.deepEqual(buildMicParams(true), { command: CMD_OPEN_MIC, params: [1] });
  assert.deepEqual(buildMicParams(false, false), { command: CMD_CLOSE_MIC, params: [0] });

  assert.equal(
    shouldAutoAcceptGroupInvite("123456789", { autoAcceptInvites: true, allowedGroups: ["123456789"] }),
    true,
  );
  assert.equal(
    shouldAutoAcceptGroupInvite("999999999", { autoAcceptInvites: true, allowedGroups: ["123456789"] }),
    false,
  );
  assert.equal(
    shouldAutoAcceptGroupInvite("999999999", { autoAcceptInvites: true, allowedGroups: ["*"] }),
    true,
  );
  assert.equal(
    shouldAutoAcceptGroupInvite("123456789", { autoAcceptInvites: false, allowedGroups: ["*"] }),
    false,
  );
});

test("NapCat bridge supports group join, speaker tracking, mic control, leave, and invite gating", async () => {
  const controlPort = await unusedLoopbackPort();
  const avPort = await unusedLoopbackPort();
  const token = "group-call-test-token-longer-than-thirty-two-bytes";
  const invoked = [];

  const fakeAVHost = http.createServer(async (req, res) => {
    const chunks = [];
    for await (const chunk of req) chunks.push(chunk);
    const body = JSON.parse(Buffer.concat(chunks).toString("utf8"));
    invoked.push(body);
    res.writeHead(200, { "Content-Type": "application/json" });
    res.end(JSON.stringify({ code: 0, data: { ok: true } }));
  });
  await new Promise((resolve) => fakeAVHost.listen(avPort, "127.0.0.1", resolve));

  const previous = {
    token: process.env.MAIBOT_QQ_CALL_BRIDGE_TOKEN,
    tokenFile: process.env.MAIBOT_QQ_CALL_BRIDGE_TOKEN_FILE,
    controlPort: process.env.MAIBOT_QQ_CALL_BRIDGE_PORT,
    avPort: process.env.MAIBOT_QQ_CALL_AV_HOST_PORT,
  };
  process.env.MAIBOT_QQ_CALL_BRIDGE_TOKEN = token;
  delete process.env.MAIBOT_QQ_CALL_BRIDGE_TOKEN_FILE;
  process.env.MAIBOT_QQ_CALL_BRIDGE_PORT = String(controlPort);
  process.env.MAIBOT_QQ_CALL_AV_HOST_PORT = String(avPort);

  const service = {
    isNull: () => false,
    addKernelAVSDKListener: () => 9,
    removeKernelAVSDKListener: () => {},
  };
  const context = {
    logger: { info() {}, warn() {}, error() {} },
    router: { get() {} },
    core: {
      selfInfo: { uid: "u_bot", uin: "1000000001" },
      context: {
        session: {
          getAVSDKService: () => service,
          getUixConvertService: () => ({
            getUin: async () => ({ uinInfo: new Map([["u_alice", "10001"]]) }),
          }),
        },
      },
      eventWrapper: {
        callNoListenerEvent: async () => new Map([["u_alice", { nick: "爱丽丝", uin: "10001" }]]),
      },
    },
  };

  const authHeaders = {
    Authorization: `Bearer ${token}`,
    "Content-Type": "application/json",
  };

  try {
    await plugin_init(context);
    const baseUrl = `http://127.0.0.1:${controlPort}`;

    // Sync group policy: whitelist 123456789
    const policyRes = await fetch(`${baseUrl}/v1/config/group-policy`, {
      method: "POST",
      headers: authHeaders,
      body: JSON.stringify({
        autoAcceptInvites: true,
        allowedGroups: ["123456789"],
        autoOpenMic: true,
      }),
    });
    assert.equal(policyRes.status, 200);

    // Non-whitelisted group invite should stay ringing without auto-accepting
    const unwhitelistedInvite = [
      SCENE_GROUP,
      "u_stranger",
      ["u_bot"],
      0,
      "999999999",
      0,
      0,
      0,
      0,
      0,
      1,
      "",
    ];
    const inviteRes = await fetch(`${baseUrl}/v1/avsdk/output`, {
      method: "POST",
      headers: authHeaders,
      body: JSON.stringify({ command: 20006, id: 0, value: unwhitelistedInvite }),
    });
    assert.equal(inviteRes.status, 200);
    await new Promise((r) => setTimeout(r, 80));
    assert.equal(
      invoked.some((item) => item.command === 5),
      false,
      "non-whitelisted group invite must not auto-accept",
    );

    // Clear ringing state by closing it so we can join 123456789
    await fetch(`${baseUrl}/v1/avsdk/output`, {
      method: "POST",
      headers: authHeaders,
      body: JSON.stringify({ command: 20011, id: 0, value: [SCENE_GROUP, "999999999", 1] }),
    });

    // Explicitly join group 123456789
    const joinRes = await fetch(`${baseUrl}/v1/calls/group/join`, {
      method: "POST",
      headers: authHeaders,
      body: JSON.stringify({ groupId: "123456789", groupName: "测试群" }),
    });
    assert.equal(joinRes.status, 200);
    const joinPayload = await joinRes.json();
    assert.equal(joinPayload.data.phase, "joining");
    assert.equal(joinPayload.data.callType, "group");
    assert.equal(joinPayload.data.groupId, "123456789");
    const startCmd = invoked.find((item) => item.command === CMD_START_CALL);
    assert.ok(startCmd, "StartCall should be posted to AV host");
    assert.equal(JSON.parse(startCmd.params[0]).relation_id, "123456789");

    // Simulate OnEnterRoomResult (20004)
    await fetch(`${baseUrl}/v1/avsdk/output`, {
      method: "POST",
      headers: authHeaders,
      body: JSON.stringify({ command: 20004, id: 0, value: [0, SCENE_GROUP, "123456789", false, "", ""] }),
    });
    // Wait for scheduled autoOpenMic (250ms)
    await new Promise((r) => setTimeout(r, 320));
    assert.ok(
      invoked.some((item) => item.command === CMD_OPEN_MIC),
      "OpenMic should be invoked automatically after entering group room",
    );

    // Simulate participant join (20008) & voice volume (20041)
    await fetch(`${baseUrl}/v1/avsdk/output`, {
      method: "POST",
      headers: authHeaders,
      body: JSON.stringify({ command: 20008, id: 0, value: ["u_alice", 0, false, false] }),
    });
    await new Promise((r) => setTimeout(r, 30));
    await fetch(`${baseUrl}/v1/avsdk/output`, {
      method: "POST",
      headers: authHeaders,
      body: JSON.stringify({ command: 20041, id: 0, value: ["u_alice", 64] }),
    });
    const currentRes = await fetch(`${baseUrl}/v1/calls/current`, { headers: authHeaders });
    const current = (await currentRes.json()).data;
    assert.equal(current.phase, "connected");
    assert.equal(current.callType, "group");
    assert.equal(current.participants.length, 1);
    assert.equal(current.activeSpeakerUid, "u_alice");
    assert.equal(current.activeSpeakerName, "爱丽丝");
    assert.equal(current.activeSpeakerVolume, 64);

    // Mute mic
    const muteRes = await fetch(`${baseUrl}/v1/calls/mic`, {
      method: "POST",
      headers: authHeaders,
      body: JSON.stringify({ open: false }),
    });
    assert.equal(muteRes.status, 200);
    assert.ok(invoked.some((item) => item.command === CMD_CLOSE_MIC));

    // Leave group call
    const leaveRes = await fetch(`${baseUrl}/v1/calls/group/leave`, {
      method: "POST",
      headers: authHeaders,
      body: JSON.stringify({}),
    });
    assert.equal(leaveRes.status, 200);
    const leavePayload = await leaveRes.json();
    assert.equal(leavePayload.left, true);
    assert.equal(leavePayload.data.phase, "ended");
    assert.ok(invoked.some((item) => item.command === CMD_QUIT));
  } finally {
    await plugin_cleanup();
    await new Promise((resolve) => fakeAVHost.close(resolve));
    for (const [key, value] of Object.entries(previous)) {
      const envName = {
        token: "MAIBOT_QQ_CALL_BRIDGE_TOKEN",
        tokenFile: "MAIBOT_QQ_CALL_BRIDGE_TOKEN_FILE",
        controlPort: "MAIBOT_QQ_CALL_BRIDGE_PORT",
        avPort: "MAIBOT_QQ_CALL_AV_HOST_PORT",
      }[key];
      if (value === undefined) delete process.env[envName];
      else process.env[envName] = value;
    }
  }
});
