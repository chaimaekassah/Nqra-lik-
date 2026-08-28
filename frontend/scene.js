import * as THREE from "three";
import { GLTFLoader } from "three/addons/loaders/GLTFLoader.js";
import { VRMLoaderPlugin, VRMUtils } from "@pixiv/three-vrm";

const MODEL_URL = "/static/models/assistant.vrm";

const ZELLIGE = {
  uniforms: {
    uTime: { value: 0 },
    uIntensity: { value: 0.35 },
  },
  vertexShader: `
    varying vec2 vUv;
    void main() {
      vUv = uv;
      gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0);
    }
  `,
  fragmentShader: `
    varying vec2 vUv;
    uniform float uTime;
    uniform float uIntensity;
    float star8(vec2 p) {
      p = abs(p);
      return min(max(p.x, p.y), (p.x + p.y) * 0.70710678);
    }
    void main() {
      vec2 uv = (vUv - 0.5) * 10.0;
      vec2 gv = fract(uv) - 0.5;
      float s = star8(gv);
      float band = smoothstep(0.22, 0.28, s) * (1.0 - smoothstep(0.36, 0.42, s));
      vec3 teal = vec3(0.09, 0.33, 0.31);
      vec3 brass = vec3(0.83, 0.66, 0.29);
      vec3 clay = vec3(0.42, 0.18, 0.12);
      vec3 night = vec3(0.05, 0.10, 0.11);
      vec3 color = mix(night, teal, band);
      color = mix(color, brass, band * (0.22 + 0.18 * sin(uTime)) * uIntensity);
      color = mix(color, clay, band * 0.12);
      float fade = smoothstep(1.12, 0.22, length(vUv - 0.5) * 1.7);
      gl_FragColor = vec4(color, fade * 0.95);
    }
  `,
};

export function createWorld(canvas, onReady) {
  const renderer = new THREE.WebGLRenderer({ canvas, antialias: true, alpha: true });
  renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
  renderer.outputColorSpace = THREE.SRGBColorSpace;
  renderer.toneMapping = THREE.ACESFilmicToneMapping;
  renderer.toneMappingExposure = 1.15;

  const scene = new THREE.Scene();
  scene.background = new THREE.Color(0x0b1c1d);

  const camera = new THREE.PerspectiveCamera(28, window.innerWidth / window.innerHeight, 0.1, 50);
  camera.position.set(0, 1.28, 2.45);

  function fit() {
    const w = canvas.clientWidth || window.innerWidth;
    const h = canvas.clientHeight || window.innerHeight;
    camera.aspect = w / Math.max(h, 1);
    camera.updateProjectionMatrix();
    renderer.setSize(w, h, false);
  }
  fit();

  scene.add(new THREE.AmbientLight(0xfff1dc, 0.62));
  scene.add(new THREE.HemisphereLight(0xffe7c2, 0x14302e, 1.05));
  const key = new THREE.DirectionalLight(0xfff6ea, 2.05);
  key.position.set(1.4, 2.6, 2.8);
  scene.add(key);
  const fill = new THREE.DirectionalLight(0x9fd4cc, 0.65);
  fill.position.set(-2.2, 1.4, 1.6);
  scene.add(fill);
  const rim = new THREE.DirectionalLight(0xd4a84b, 0.62);
  rim.position.set(0.2, 1.8, -2.4);
  scene.add(rim);
  const lanternL = new THREE.PointLight(0xe2b15a, 0.55, 6, 1.6);
  lanternL.position.set(-1.35, 1.55, 0.85);
  scene.add(lanternL);
  const lanternR = new THREE.PointLight(0xe2b15a, 0.4, 6, 1.6);
  lanternR.position.set(1.35, 1.45, 0.7);
  scene.add(lanternR);

  const wallMat = new THREE.ShaderMaterial({
    uniforms: {
      uTime: { value: 0 },
      uIntensity: { value: 0.28 },
    },
    vertexShader: `
      varying vec2 vWorldXY;
      void main() {
        vec4 world = modelMatrix * vec4(position, 1.0);
        vWorldXY = world.xy;
        gl_Position = projectionMatrix * viewMatrix * world;
      }
    `,
    fragmentShader: `
      varying vec2 vWorldXY;
      uniform float uTime;
      uniform float uIntensity;
      float star8(vec2 p) {
        p = abs(p);
        return min(max(p.x, p.y), (p.x + p.y) * 0.70710678);
      }
      void main() {
        vec2 uv = vWorldXY * 10.0 + vec2(0.31, 0.17);
        vec2 gv = fract(uv) - 0.5;
        float s = star8(gv);
        float band = smoothstep(0.2, 0.27, s) * (1.0 - smoothstep(0.34, 0.4, s));
        vec3 teal = vec3(0.10, 0.34, 0.32);
        vec3 brass = vec3(0.78, 0.60, 0.24);
        vec3 clay = vec3(0.38, 0.16, 0.10);
        vec3 night = vec3(0.05, 0.11, 0.12);
        vec3 color = mix(night, teal, band);
        color = mix(color, brass, band * (0.16 + 0.12 * sin(uTime * 0.7)) * uIntensity);
        color = mix(color, clay, (1.0 - band) * 0.07);
        gl_FragColor = vec4(color, 1.0);
      }
    `,
  });
  const wall = new THREE.Mesh(new THREE.PlaneGeometry(22, 14), wallMat);
  wall.position.set(0, 1.4, -2.4);
  scene.add(wall);

  const holder = new THREE.Group();
  holder.position.y = 0;
  scene.add(holder);

  const clock = new THREE.Clock();
  const state = { mode: "idle", mouth: 0, blink: 0, nextBlink: 2.5, intensity: 0.3 };
  let vrm = null;
  let lookY = 1.42;
  let pointer = { x: 0, y: 0 };
  let analyser = null;
  let freqData = null;

  window.addEventListener("pointermove", (event) => {
    pointer.x = (event.clientX / window.innerWidth) * 2 - 1;
    pointer.y = (event.clientY / window.innerHeight) * 2 - 1;
  });
  window.addEventListener("resize", fit);

  function setMode(mode) {
    state.mode = mode;
    if (mode !== "speaking") state.mouth = 0;
  }
  function setMouthOpen(amount) {
    state.mouth = THREE.MathUtils.clamp(amount, 0, 1);
  }
  function attachAudio(audioEl) {
    const Ctx = window.AudioContext || window.webkitAudioContext;
    if (!Ctx) return;
    if (!attachAudio.ctx) attachAudio.ctx = new Ctx();
    const ctx = attachAudio.ctx;
    if (ctx.state === "suspended") ctx.resume();
    try {
      if (!analyser) {
        analyser = ctx.createAnalyser();
        analyser.fftSize = 256;
        freqData = new Uint8Array(analyser.frequencyBinCount);
        analyser.connect(ctx.destination);
      }
      ctx.createMediaElementSource(audioEl).connect(analyser);
    } catch (error) {
      /* already connected */
    }
  }

  function applyFace(dt) {
    if (!vrm?.expressionManager) return;
    const em = vrm.expressionManager;
    em.setValue("aa", state.mouth);
    em.setValue("oh", state.mouth * 0.35);
    em.setValue("ih", state.mouth * 0.12);
    em.setValue("blink", state.blink);
    em.setValue("happy", state.mode === "idle" ? 0.08 : 0.04);
    em.update();
    restArms(vrm);
    if (vrm.lookAt) {
      vrm.lookAt.target = camera;
      vrm.lookAt.update(dt);
    }
    vrm.update(dt);
  }

  function tick() {
    const dt = clock.getDelta();
    const t = clock.elapsedTime;
    wallMat.uniforms.uTime.value = t;
    const target =
      state.mode === "listening" ? 0.9 :
      state.mode === "thinking" ? 0.5 :
      state.mode === "speaking" ? 0.85 : 0.32;
    state.intensity += (target - state.intensity) * 0.06;
    wallMat.uniforms.uIntensity.value = state.intensity * 0.85;

    if (state.mode === "speaking") {
      let amp = 0.22 + 0.4 * (0.5 + 0.5 * Math.sin(t * 16)) * (0.5 + 0.5 * Math.sin(t * 27));
      if (analyser && freqData) {
        analyser.getByteFrequencyData(freqData);
        let sum = 0;
        for (let i = 2; i < 24; i += 1) sum += freqData[i];
        amp = Math.min(1, Math.pow(sum / (22 * 255) * 1.9, 1.1));
      }
      state.mouth += (amp - state.mouth) * 0.4;
    } else {
      state.mouth += (0 - state.mouth) * 0.2;
    }

    state.nextBlink -= dt;
    if (state.nextBlink <= 0) {
      state.blink = 1;
      state.nextBlink = 2.3 + Math.random() * 3;
    }
    state.blink = Math.max(0, state.blink - dt * 8);

    if (holder.children.length) {
      holder.rotation.y = pointer.x * 0.1;
      holder.position.y = Math.sin(t * 1.3) * 0.008;
    }
    camera.position.x += (pointer.x * 0.08 - camera.position.x) * 0.05;
    camera.lookAt(0, lookY, 0);
    applyFace(dt);
    renderer.render(scene, camera);
    requestAnimationFrame(tick);
  }
  tick();

  loadAvatar(holder).then((loaded) => {
    vrm = loaded;
    if (!loaded?.humanoid) return;
    loaded.scene.updateMatrixWorld(true);
    const head = loaded.humanoid.getNormalizedBoneNode("head");
    const pos = new THREE.Vector3();
    if (head) head.getWorldPosition(pos);
    lookY = (pos.y || 1.35) - 0.16;
    camera.position.set(0, lookY + 0.04, 2.22);
    camera.lookAt(0, lookY, 0);
  });

  onReady?.({ setMode, setMouthOpen, attachAudio });
  return { setMode, setMouthOpen, attachAudio };
}

async function loadAvatar(holder) {
  const loader = new GLTFLoader();
  loader.register((parser) => new VRMLoaderPlugin(parser));
  try {
    const gltf = await loader.loadAsync(MODEL_URL);
    const loaded = gltf.userData.vrm;
    if (!loaded) throw new Error("VRM missing");
    loaded.scene.traverse((obj) => {
      obj.frustumCulled = false;
    });
    VRMUtils.rotateVRM0(loaded);
    restArms(loaded);
    holder.add(loaded.scene);
    return loaded;
  } catch (error) {
    console.error(error);
    return null;
  }
}

function restArms(vrm) {
  const bone = (name) => vrm.humanoid?.getNormalizedBoneNode(name);
  const pose = window.__armRest || {
    ls: 0.05,
    rs: -0.05,
    lx: 0,
    ly: 0.06,
    lz: -1.45,
    rx: 0,
    ry: -0.06,
    rz: 1.45,
    llx: 0.08,
    lly: 0.04,
    llz: 0,
    rlx: 0.08,
    rly: -0.04,
    rlz: 0,
  };
  const leftShoulder = bone("leftShoulder");
  const rightShoulder = bone("rightShoulder");
  const left = bone("leftUpperArm");
  const right = bone("rightUpperArm");
  const leftLower = bone("leftLowerArm");
  const rightLower = bone("rightLowerArm");
  if (leftShoulder) leftShoulder.rotation.set(0, 0, pose.ls);
  if (rightShoulder) rightShoulder.rotation.set(0, 0, pose.rs);
  if (left) left.rotation.set(pose.lx, pose.ly, pose.lz);
  if (right) right.rotation.set(pose.rx, pose.ry, pose.rz);
  if (leftLower) leftLower.rotation.set(pose.llx, pose.lly, pose.llz);
  if (rightLower) rightLower.rotation.set(pose.rlx, pose.rly, pose.rlz);
}
