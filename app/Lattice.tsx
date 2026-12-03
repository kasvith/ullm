import { useEffect, useRef } from "react";

// The model as it sits on the GPU: one tile per weight. Brightness is the weight's size (16 levels at 4-bit); tiles
// share a scale in the runtime's quantization groups (16 weights at 8-bit, 32 at 4-bit); a few columns run hot, like
// a real model's outlier channels. Tiles fill in load order behind an amber front, and a read sweep passes over them
// while a reply is written. WebGL, not the WebGPU device: it must never queue behind inference.
const FS = `precision highp float;
uniform vec2 uRes;
uniform float uDpr, uTime, uProg, uLoad, uCell, uGroup, uLevels, uAct, uFade;
float h(vec2 p){p=fract(p*vec2(123.34,456.21));p+=dot(p,p+45.32);return fract(p.x*p.y);}
void main(){
  vec2 size=uRes/uDpr;
  vec2 px=vec2(gl_FragCoord.x,uRes.y-gl_FragCoord.y)/uDpr;
  vec2 c=floor(px/uCell), f=fract(px/uCell);
  float cols=floor(size.x/uCell), rows=ceil(size.y/uCell);
  float idx=c.y*cols+c.x, front=uProg*cols*rows;
  float g=(h(c)+h(c+17.1)+h(c+41.7)-1.5)*2.;
  float grp=uGroup>0.?floor(c.x/uGroup):c.x+c.y*977.;
  float sc=.55+.9*h(vec2(grp,c.y*1.3));
  float hot=step(.982,h(vec2(c.x,7.)))*1.4;
  float lum=clamp(abs(g)/3.*sc*(1.+hot),0.,1.);
  lum=floor(lum*uLevels+.5)/uLevels;
  float sweep=fract(uTime*.45), d=c.y/rows-sweep;
  float read=uAct*exp(-d*d*260.);
  lum=clamp(lum*(1.+read*1.6),0.,1.);
  float ph=dot(px,vec2(.0011,.0017))+.12*sin(px.x*.004+uTime*.07)+uTime*.012;
  vec3 film=.5+.5*cos(6.2832*(ph+vec3(0.,.33,.67)));
  vec3 lit=mix(vec3(.86,.87,.89),film,.38);
  float gp=1./uCell;
  vec2 e=smoothstep(vec2(0.),vec2(gp),f)*smoothstep(vec2(0.),vec2(gp),1.-f-gp);
  float tile=e.x*e.y;
  float shade=.8+.35*(1.-(f.x+f.y)*.5);
  float filled=step(idx+.5,front), loading=uLoad;
  vec3 empty=vec3(.098,.102,.116);
  vec3 col=mix(empty,empty+lit*lum*.62*shade,filled);
  vec3 amber=vec3(.949,.761,.188);
  col+=amber*filled*loading*exp(-(front-idx)/(cols*1.2))*(.35+.2*sin(uTime*3.));
  col=mix(col,amber,loading*step(abs(idx-floor(front)),.5)*.85);
  float band=exp(-pow((px.x+px.y*.6)*.0022-mod(uTime*.05,4.)+1.,2.)*5.);
  col+=lit*band*.07*filled;
  col=mix(vec3(.071,.074,.082),col,tile);
  vec2 q=px/size-.5;
  col*=1.-.45*dot(q,q);
  float fade=uFade>0.?smoothstep(size.y,size.y-uFade,px.y):1.;
  col=mix(vec3(.09,.094,.106),col,fade*fade);
  gl_FragColor=vec4(col,1.);
}`;
const LOOK: Record<number, [cell: number, group: number, levels: number]> = {
  16: [13, 0, 1023],
  8: [9, 16, 255],
  4: [6, 32, 15],
};

// loading: weights are on their way (the amber front); with nothing loaded and nothing loading, an empty, still grid
type Props = { progress: number; loading: boolean; bits: number; active: boolean; fade?: number; className?: string };

export function Lattice(props: Props) {
  const canvas = useRef<HTMLCanvasElement>(null);
  const now = useRef(props); // what the next frame draws
  const kick = useRef(() => {}); // ask for a frame

  useEffect(() => {
    now.current = props;
    kick.current();
  });

  useEffect(() => {
    const cv = canvas.current!,
      gl = cv.getContext("webgl", { antialias: false });
    if (!gl) return; // no WebGL: the panel's plain ground shows
    // the program and its uniforms; again after the GPU process drops the context and gives it back
    let U: Record<string, WebGLUniformLocation | null> = {};
    const setup = () => {
      const p = gl.createProgram();
      for (const [type, src] of [
        [gl.VERTEX_SHADER, "attribute vec2 a;void main(){gl_Position=vec4(a,0.,1.);}"],
        [gl.FRAGMENT_SHADER, FS],
      ] as const) {
        const s = gl.createShader(type)!;
        gl.shaderSource(s, src);
        gl.compileShader(s);
        gl.attachShader(p, s);
      }
      gl.bindAttribLocation(p, 0, "a");
      gl.linkProgram(p);
      // oxlint-disable-next-line react/hooks -- WebGL's useProgram, not a hook
      gl.useProgram(p);
      gl.bindBuffer(gl.ARRAY_BUFFER, gl.createBuffer());
      gl.bufferData(gl.ARRAY_BUFFER, new Float32Array([-1, -1, 3, -1, -1, 3]), gl.STATIC_DRAW);
      gl.enableVertexAttribArray(0);
      gl.vertexAttribPointer(0, 2, gl.FLOAT, false, 0, 0);
      U = Object.fromEntries(
        ["uRes", "uDpr", "uTime", "uProg", "uLoad", "uCell", "uGroup", "uLevels", "uAct", "uFade"].map((n) => [
          n,
          gl.getUniformLocation(p, n),
        ]),
      );
    };

    const still = matchMedia("(prefers-reduced-motion: reduce)").matches;
    // the clock runs only while the lattice moves, so it picks up where it stopped (no jump when a reply starts);
    // act eases the read sweep in and out
    let raf = 0,
      clock = 20,
      last = 0,
      act = 0;
    const draw = () => {
      raf = 0;
      if (gl.isContextLost()) return;
      const t = performance.now(),
        dt = last ? Math.min((t - last) / 1e3, 0.1) : 0;
      const v = now.current,
        d = Math.min(devicePixelRatio || 1, 2),
        w = Math.max(1, Math.round(cv.clientWidth * d)),
        h = Math.max(1, Math.round(cv.clientHeight * d));
      if (cv.width !== w || cv.height !== h) [cv.width, cv.height] = [w, h];
      const [c, g, l] = LOOK[v.bits] ?? LOOK[16]!;
      act = still ? +v.active : act + (+v.active - act) * Math.min(1, dt * 4);
      if (!still) clock += dt;
      gl.viewport(0, 0, w, h);
      gl.uniform2f(U.uRes!, w, h);
      gl.uniform1f(U.uDpr!, d);
      gl.uniform1f(U.uTime!, clock);
      gl.uniform1f(U.uProg!, v.progress);
      gl.uniform1f(U.uLoad!, +v.loading);
      gl.uniform1f(U.uCell!, c);
      gl.uniform1f(U.uGroup!, g);
      gl.uniform1f(U.uLevels!, l);
      gl.uniform1f(U.uAct!, act);
      gl.uniform1f(U.uFade!, v.fade ?? 0);
      gl.drawArrays(gl.TRIANGLES, 0, 3);
      // keep moving only while the GPU is busy (weights loading, a reply being written) and the sweep fades out
      const moving = !still && (v.loading || v.active || act > 0.005);
      last = moving ? t : 0;
      if (moving) raf = requestAnimationFrame(draw);
    };
    const lost = (e: Event) => (e.preventDefault(), cancelAnimationFrame(raf), (raf = 0)); // preventDefault: ask for it back
    const restored = () => (setup(), kick.current());
    cv.addEventListener("webglcontextlost", lost);
    cv.addEventListener("webglcontextrestored", restored);
    if (!gl.isContextLost()) setup();
    kick.current = () => void (raf ||= requestAnimationFrame(draw));
    const ro = new ResizeObserver(() => kick.current());
    ro.observe(cv);
    kick.current();
    return () => {
      cancelAnimationFrame(raf);
      ro.disconnect();
      cv.removeEventListener("webglcontextlost", lost);
      cv.removeEventListener("webglcontextrestored", restored);
      kick.current = () => {};
    };
  }, []);

  return <canvas ref={canvas} aria-hidden className={props.className} />;
}
