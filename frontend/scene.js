import * as THREE from "three";
import { GLTFLoader } from "three/addons/loaders/GLTFLoader.js";
import { VRMLoaderPlugin, VRMUtils } from "@pixiv/three-vrm";

const MODEL_URL = "/static/models/assistant.vrm";
const BACKGROUND_URL = "/static/avatar-background.png";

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

  const backgroundTexture = new THREE.TextureLoader().load(BACKGROUND_URL, (texture) => {
    texture.colorSpace = THREE.SRGBColorSpace;
    fitBackdrop();
  });
  backgroundTexture.colorSpace = THREE.SRGBColorSpace;
  const backdrop = new THREE.Mesh(
    new THREE.PlaneGeometry(1, 1),
    new THREE.MeshBasicMaterial({ map: backgroundTexture }),
  );
  backdrop.position.set(0, 1.4, -2.4);
  backdrop.renderOrder = -1;
  scene.add(backdrop);

  function fitBackdrop() {
    const image = backgroundTexture.image;
    if (!image?.width || !image?.height) return;
    const distance = Math.abs(camera.position.z - backdrop.position.z);
    const viewHeight = 2 * Math.tan(THREE.MathUtils.degToRad(camera.fov / 2)) * distance;
    const viewWidth = viewHeight * camera.aspect;
    const imageAspect = image.width / image.height;
    const scale = Math.max(viewWidth / imageAspect, viewHeight);
    backdrop.scale.set(imageAspect * scale, scale, 1);
  }

  function fit() {
    const w = canvas.clientWidth || window.innerWidth;
    const h = canvas.clientHeight || window.innerHeight;
    camera.aspect = w / Math.max(h, 1);
    camera.updateProjectionMatrix();
    renderer.setSize(w, h, false);
    fitBackdrop();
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

  const holder = new THREE.Group();
  holder.position.y = 0;
  scene.add(holder);

  const clock = new THREE.Clock();
  const state = { mode: "idle", mouth: 0, blink: 0, nextBlink: 2.5 };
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
    fitBackdrop();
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
