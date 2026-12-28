// Diagnostic perspective renderer. Uses only the current branch's exported state.
// Chromium filters live canvases and decoded screenshots differently, even
// with high smoothing. Match the Movement, Chase and Lane Drive Gym captures.
async function drawMovementObservation(pen,canvas) {
  const frame=new Image();
  frame.src=canvas.toDataURL("image/png");
  await frame.decode();
  pen.drawImage(frame,0,0,pen.canvas.width,pen.canvas.height);
}

function render3D(canvas,s,id) {
  // The pinned 854x480 browser displays a 960x540 scene at 822x462.375
  // CSS px. Chromium rounds the painted height, then captures 463 rows.
  // Resolve a 2x2 subpixel grid before the browser-scale reduction.
  if((s.goal || ((s.coins||s.target) && canvas.dataset.public==="true")) && !canvas.dataset.samples){
    if(!canvas._room){
      const buffer=document.createElement("canvas"),view=document.createElement("canvas");
      view.width=960;view.height=540;
      buffer.width=2*view.width;buffer.height=2*view.height;
      buffer.dataset.samples="4";
      canvas._room={view,buffer};
    }
    const {buffer,view}=canvas._room;
    buffer.dataset.public=canvas.dataset.public;
    render3D(buffer,s,id);
    view.getContext("2d").drawImage(buffer,0,0,960,540);
    const pen=canvas.getContext("2d");
    pen.save();pen.fillStyle="#fff";pen.fillRect(0,0,canvas.width,canvas.height);
    pen.drawImage(view,0,0,canvas.width,Math.round(canvas.width*540/960));
    pen.restore();
    return;
  }
  const ctx=canvas.getContext("2d"), W=canvas.width, H=canvas.height;
  const {sin,cos,PI,hypot,min,max,atan2}=Math;
  const drive=!!s.road, lane=!!s.coins, chase=!!s.target, nav=!!s.goal;
  const depot=id.endsWith("combat_arena"), car=drive||lane, third=car||chase||s.melee;
  const x=s.x, z=drive?s.y:s.z, yaw=drive?s.angle:lane?PI/2:s.yaw-(nav||depot?PI/2:0);
  const fx=cos(yaw),fz=sin(yaw),rx=-fz,rz=fx;
  // Default camera rigs from Player-1 (MIT, notices/Player-1.txt).
  // Each FOV is vertical. A lane car steers within a fixed-width shot.
  const height=s.height_scale??1,distance=s.distance_scale??1;
  const fov=(drive?62:lane?60:chase?68:s.melee?66:70)+(s.fov_offset??0);
  const back=(lane?5.8:4.8)*distance;
  const pitch=drive?atan2((.55-2.7)*height,back+1.7):lane?atan2((-.15-3.8)*height,back+8.7):
    (third?-1:1)*(s.pitch+(s.pitch_offset??0));
  const focal=H/(2*Math.tan(fov*PI/360)), cy=cos(pitch), sy=sin(pitch);
  let ox=x, oz=z, oy=nav?1.65*height:depot?s.y+1.35*height:1.48*height, avatar=true;
  const boxes=s.boxes?s.boxes.slice():[];
  if(nav){
    const barriers=s.barriers||[[0,-6.5,3.4,1.3],[-3.6,-9,1.8,1.4],[3.6,-9,1.8,1.4]];
    const heights=[.85,barriers[0][2]===2.4?.85:1,barriers[0][2]===2.6?.9:1];
    boxes.push(...barriers.map((p,i)=>[...p,heights[i]]),
      [-8.12,-8,.24,16,3.6],[8.12,-8,.24,16,3.6],[0,.12,16,.24,3.6],[0,-16.12,16,.24,3.6]);
  }
  if(chase){
    if(!s.boxes)for(const a of [8,20])for(const b of [8,20])
      boxes.push([a,b,5.4,5.4],[a,b+(b<14?4.25:-4.25),3.1,1.25]);
    // The missing corners are streets' boundaries, not solid buildings.
    if(s.boxes)boxes.splice(-4);
    boxes.forEach((p,i)=>boxes[i]=[...p,p[2]>4?3.8:1.35]);
    for(const i of [-.15,28.15]) {
      boxes.push([i,14,.3,18,1.55],[14,i,18,.3,1.55]);
      for(const j of [2.5,25.5]){
        const k=i<0?4.85:23.15;
        boxes.push([k,j,.3,5,1.55],[j,k,5,.3,1.55]);
      }
    }
  }
  if(car){
    ox=lane?0:x-back*fx;oz=z-back*fz;oy=(lane?3.8:2.7)*height;
  }else if(third){
    const [left,right,low,high]=chase?[.32,27.68,.32,27.68]:s.bounds;
    const front=chase?.8:.88, side=chase?0:left===-20?-.52:.52;
    const ax=min(right,max(left,x+fx*front+rx*side)),az=min(high,max(low,z+fz*front+rz*side));
    const limit=(p,d,a,b)=>d>0?(p-a)/d:d<0?(p-b)/d:Infinity;
    const arm=min(distance*(chase?hypot(3.2,1.08):hypot(3.88,1.49)),limit(ax,fx*cy,left,right),limit(az,fz*cy,low,high));
    ox=ax-fx*cy*arm;oz=az-fz*cy*arm;oy=(chase?.82:.92)*height-sy*arm;
    // Sweep the camera arm against expanded cover and retract before the
    // closest hit. Looking through a nearby building can reveal the target.
    const start=chase?1.05:1.18,dx=ox-x,dy=oy-start,dz=oz-z,len=hypot(dx,dy,dz);
    let amount=1;
    const pad=chase?.13:.12;
    for(const [a,b,w,d,h] of boxes){
      let near=0,far=1;
      for(const [p,v,l,r] of [[x,dx,a-w/2-pad,a+w/2+pad],[z,dz,b-d/2-pad,b+d/2+pad],[start,dy,0,h+pad]]){
        if(Math.abs(v)<1e-10){if(p<l||p>r)far=-1;continue}
        const u=(l-p)/v,t=(r-p)/v;
        near=max(near,min(u,t));far=min(far,max(u,t));
      }
      if(near<=far&&len>1e-5)amount=min(amount,max(chase?.08:0,len*near-(chase?.03:.04))/len);
    }
    ox=x+dx*amount;oy=start+dy*amount;oz=z+dz*amount;
    avatar=chase?hypot(ox-x,oz-z)>.48:len*amount>.85;
  }
  const amber="#ffc157", mint="#55f2bc", ink="#122b40";
  const line=(a,b,color,width=1)=>{
    ctx.strokeStyle=color;ctx.lineWidth=width;ctx.beginPath();ctx.moveTo(...a);ctx.lineTo(...b);ctx.stroke();
  };
  const poly=(points,color,edge=null)=>{
    ctx.beginPath();for(const pt of points)ctx.lineTo(...pt);ctx.closePath();
    ctx.fillStyle=color;ctx.fill();
    if(edge){ctx.lineWidth=.7;ctx.strokeStyle=edge;ctx.stroke()}
  };
  function gradient(start,end,colors) {
    const g=ctx.createLinearGradient(0,start,0,end);
    colors.forEach((c,i)=>g.addColorStop(i/(colors.length-1),c));return g;
  }
  const horizon=H/2+focal*Math.tan(pitch);
  ctx.save();ctx.setTransform(1,0,0,1,0,0);
  ctx.fillStyle=s.spear?"#b9d3dc":nav?"#aac6d5":gradient(horizon-380,horizon,["#78afcf","#b5d5df","#d6e3e0"]);
  if(s.melee)ctx.fillStyle="#b9d4ce";
  if(lane)ctx.fillStyle="#bcdde5";
  if(chase)ctx.fillStyle="#b6cfd7";
  ctx.fillRect(0,0,W,H);
  for(let i=0;drive&&i<2;i++){
    const ridge=[[0,horizon],[W,horizon]];
    for(let j=W+15;j>=-15;j-=15){
      const a=j*.013+yaw*6+i*2;
      ridge.push([j,horizon-53+22*i+14*sin(a)+8*cos(3.5*a)+3*sin(a*9)]);
    }
    poly(ridge,i?"#4c797c":"#77a1a3");
  }
  ctx.fillStyle=gradient(horizon,horizon+450,car?["#aac58f","#8ba981","#728e6f"]:nav?["#778b9b","#8194a4"]:chase?["#bcb8ae","#e5e1d5"]:["#c6c9bc","#89958f"]);
  if(lane)ctx.fillStyle="#afc3a5";
  if(s.spear)ctx.fillStyle="#969fa0";
  if(s.melee)ctx.fillStyle="#949888";
  const groundLine=lane?horizon+focal*oy/100:horizon;
  ctx.fillRect(0,groundLine,W,H+Math.abs(groundLine));
  function view([a,b,c]) {
    const u=a-ox,v=b-oy,w=c-oz,t=u*fx+w*fz;
    return [(lane?-1:1)*(u*rx+w*rz),v*cy-t*sy,t*cy+v*sy];
  }
  const screen=([a,b,c])=>[W/2+a*focal/c,H/2-b*focal/c];
  const faces=[];
  function face(points,color,edge=null,layer=0,camera=false) {
    const vertices=camera?points:points.map(view), out=[];
    let a=vertices.at(-1);
    for (const b of vertices) {
      if ((a[2]>.08)!==(b[2]>.08)) {
        const t=(.08-a[2])/(b[2]-a[2]);
        out.push(a.map((v,i)=>v+(b[i]-v)*t));
      }
      if(b[2]>.08)out.push(b);
      a=b;
    }
    if(out.length<3)return;
    const pixels=out.map(screen);
    if(pixels.every(p=>p[0]<0)||pixels.every(p=>p[0]>W)||pixels.every(p=>p[1]<0)||pixels.every(p=>p[1]>H))return;
    faces.push({layer,pixels,color,edge,inverse:out.map(p=>1/p[2])});
  }
  const floor=(a,b,w,d,color,layer=50,y=0)=>face([[a-w/2,y,b-d/2],[a+w/2,y,b-d/2],[a+w/2,y,b+d/2],[a-w/2,y,b+d/2]],color,null,layer);
  function box(a,b,w,d,h,colors,base=0,angle=0,offset=0) {
    const points=[[-1,-1],[1,-1],[1,1],[-1,1]].map(([i,j])=>[
      a+(cos(angle)*w*i-sin(angle)*d*j)/2,base,b+(sin(angle)*w*i+cos(angle)*d*j)/2]);
    const top=points.map(([X,Y,Z])=>[X,Y+h,Z]);
    for(let i=0;i<4;i++){
      const j=(i+1)%4, p=points[i],q=points[j];
      if((q[0]-p[0])*(oz-p[2])-(q[2]-p[2])*(ox-p[0])<0)
        face([p,q,top[j],top[i]],colors[i%2],null,offset);
    }
    if(oy>base+h)face(top,colors[2],null,offset-.01);
  }
  const wall=["#41627f","#395671","#b6ddd8"], crate=["#ac654d","#864741","#f0b879"];
  const red=["#df564a","#af3a46","#ff9161"];
  const black=["#192f42","#142237","#37566a"], gold=["#cb7937","#95522e",amber];
  const stone=["#c0ccd3","#a6b7c3","#dee6eb"], trim=["#364f68","#253b50","#63778c"];
  const white=["#f1f3ef","#d7e3e7","#ffffff"], teal=["#7acbb9","#b1e4d8","#c7ece4"];
  if(!car){
    if(chase){
      // NeighborhoodChaseLayout and CourtyardChaseScene, Player-1 (MIT).
      floor(14,14,90,90,"#859478",90,-.025);
      floor(14,14,28,18,"#c8c5b9",80);
      floor(14,14,18,28,"#c8c5b9",80);
      floor(14,14,4.2,28,"#d4d0c5",70,.007);
      floor(14,14,28,4.2,"#d4d0c5",70,.008);
      const leaf=["#036453","#087964","#238e73"];
      for(const [i,[a,b]] of [[2,2],[26,2],[2,26],[26,26],[-3,10],[31,18],[10,-3],[18,31]].entries()){
        const h=4+.4*(i%3);
        box(a,b,.23,.23,h*.82,crate);
        for(const j of [-1,0,1]){
          const r=(i%2?1.9:1.42)-.33*Math.abs(j);
          box(a+j*.48,b+j*.35,r,r,.45,leaf,h-.45-.75*Math.abs(j),i*.7);
        }
      }
    }
    for(let k=-14;!chase&&!nav&&!s.spear&&!s.melee&&k<=14;k++){
      floor(Math.floor(x)+k,z,.025,30,"#ccebef38");
      floor(x,Math.floor(z)+k,30,.025,"#ccebef38");
    }
    // Spear courtyard galleries and masonry follow the procedural layout
    // in Player-1 base_3d_duel/scene.js (MIT, notices/Player-1.txt).
    const jade=["#1f464d","#2f5960","#41636b"],plaster=["#a3a7a2","#929996","#ced0c7"];
    // The warm plaster of the monastery, unlike the inspector's blue
    // stripe, leaves a contrasting backdrop behind a raised steel blade.
    // Wall bands and roof framing follow base_3d_melee_arena/scene.js.
    const lime=["#b7af97","#aaa48f","#c3bead"],cypress=["#587262","#526b5d","#70897a"];
    if(s.melee){
      for(const [i,[a,b,w,d]] of s.regions.slice(0,4).entries()){
        if(i===1||i===3){
          for(let t=-d/2+.6;t<d/2;t+=2.4){
            box(a,b+t,w+.55,.23,.25,jade,4.225);
            box(a,b+t,w+.8,1.9,.16,jade,4.51);
          }
        }else for(const j of [-1,1]){
          floor(a+j*(w/2-.8),b,.05,d-1.6,cypress[0]);
          floor(a,b+j*(d/2-.8),w-1.6,.05,cypress[0]);
        }
      }
    }
    if(s.spear){
      // Sight lines above the perimeter wall include the tree crowns.
      for(const [u,v,h] of [[-16,-9,7],[16,9,6],[-8,-16,6.5],[8,-16,7.5],[-8,16,7],[8,16,6.5]]){
        const leaf=["#016d63","#00766d","#25877e"];
        box(u,v,.55,.55,h*.75,crate);
        box(u,v,h*.42,h*.42,h*.4,leaf,h*.55,.4);
        box(u,v,h*.33,h*.33,h*.08,leaf,h*.92,.4);
      }
      for(const i of [-1,1]){
        box(i*9,0,6,12,.22,jade,3.94);
        for(let j=-5;j<=5;j+=2.5)box(i*9,j,6,.16,.12,plaster,3.82);
        for(const j of [-4.6,-1.55,1.55,4.6])box(i*12.3,j,.5,.5,4.1,plaster);
        // Underside of the canopy is visible from inside the galleries.
        floor(i*9,0,6,12,"#345e64",0,3.94);
      }
    }
    for(const [a,b,w,d,h] of boxes) {
      if(chase){
        const sand=["#b2a78c","#a29782","#c8bfa8"],cap=["#244846","#203e40","#476562"];
        if(h>3){
          // Keep the entire occupied plinth. Recess the facade above
          // street level so paths along the building stay visible.
          const plaster=["#b5b8c4","#9c9faa","#dadbe1"],base=["#353d56","#323854","#545a72"];
          const roof=b<14&&a>14?base:["#378e63","#4db07c","#6ec99a"];
          const X=w*.455,Z=d*.455,Y=2.73;
          floor(a+.41,b+.18,w+.8,d+.35,"#60594440",25);
          box(a,b,w,d,.34,sand);
          box(a,b,X*2,Z*2,.18,base,.34);
          box(a,b,2*X-.04,2*Z-.04,Y-.52,plaster,.52);
          for(const sign of [-1,1]){
            const g=b+sign*Z;
            face([[a-X,Y,g],[a+X,Y,g],[a,h,g]],plaster[0]);
            face([[a+sign*X*1.08,Y,b-Z*1.07],[a+sign*X*1.08,Y,b+Z*1.07],
                  [a,h,b+Z*1.07],[a,h,b-Z*1.07]],roof[sign===1?1:2]);
            for(const t of [-1,1]){
              box(a+t*X*.55,g,.96,.11,.86,base,1.13);
              box(a+t*X*.55,g,.79,.13,.68,["#88a5c0","#526884","#a4b8ce"],1.22);
              box(a+sign*X,b+t*Z*.46,.11,1.01,.75,base,1.23);
              box(a+sign*X,b+t*Z*.46,.13,.85,.61,["#536b88","#87a1c5","#b5c4cc"],1.3);
            }
          }
          box(a,b+(b>14?-Z:Z),.86,.13,1.62,base,.52);
        }else if(h===1.35){
          box(a,b,w,d,h*.7,sand);
          box(a,b,w,d,h*.3,["#556f4c","#4b6146","#748862"],h*.7);
        }else{
          box(a,b,w,d,.32,cap);
          box(a,b,w,d,h-.43,sand,.32);
          box(a,b,w,d,.11,white,h-.11);
        }
      }else if(s.spear){
        if(h>2.8){
          box(a,b,w,d,h,["#b09c88","#b6a58f","#b7af9d"]);
          box(a,b,w+.02,d+.02,.98,["#926142","#a46e4f","#ad805b"]);
          box(a,b,w+.02,d+.02,.49,["#ae876c","#a98b77","#bcb09b"],h-.49);
        }else{
          const foot=min(.3,h/3);
          box(a,b,w,d,h,plaster);
          box(a,b,w+.008,d+.008,foot,jade);
          box(a,b,w+.008,d+.008,.14,["#ccc9b8","#bcbbae","#e1dcca"],h-.14);
          if(d>w&&h>1.8)box(a,b,w+.012,d-.45,1.7,jade,.55*h-.85);
          floor(a+.36*h,b+.13*h,w+.72*h,d+.26*h,"#788486",25);
        }
      }else if(s.melee){
        if(h>2){
          box(a,b,w,d,.36,cypress);
          box(a,b,w,d,h-.5,lime,.36);
          box(a,b,w,d,.14,["#c2bfaf","#bebaa8","#e0dccb"],h-.14);
          const vertical=w<d,length=max(w,d);
          for(let t=-length/2+.3;t<length/2;t+=3.8){
            const X=a+(vertical?0:t),Z=b+(vertical?t:0);
            box(X,Z,.3,.3,5.5,jade);
            box(X,Z,.48,.48,.16,lime,4.27);
          }
          box(a,b,vertical?.65:w,vertical?d:.65,.18,cypress,4.47);
        }else{
          box(a,b,w,d,h-.07,["#797c68","#767a68","#848775"]);
          box(a,b,w,d,.07,cypress,h-.07);
          if(w===1.8&&d===1.8){
            // Only the two garden planters carry trees in level.js.
            box(a,b,.2,.2,2,crate,h);
            box(a,b,1.7,1.7,1.8,["#057e73","#047167","#19978c"],h+1.7,.33);
          }
        }
      }else if(nav&&h>2){
        // Relief faces the room. Centering it on each wall changes occlusion
        // of the windows and the horizontal panel near the camera horizon.
        const vertical=w<d,length=max(w,d);
        const normal=vertical?Math.sign(a):Math.sign(b+8);
        const pane=(p,base,height,palette,width,extent,offset=0)=>{
          const inset=normal*(.14+offset);
          box(a+(vertical?-inset:p),b+(vertical?p:-inset),vertical?extent:width,
            vertical?width:extent,height,palette,base);
        };
        // The west wall faces away from the room's (-5,12,-1) sun.
        // As for the cap, colors approximate the lit and ambient materials.
        const shade=vertical&&normal<0;
        box(a,b,w,d,h-.32,["#a9b3ba",shade?"#a5b0b9":"#c2cacf",stone[2]],.32);
        box(a,b,w,d,.32,["#1a293c","#233d55",trim[2]]);
        pane(0,.91,.5,["#223a54","#375570",trim[2]],length-.02,.014);
        const sill=["#c8cbcc","#dddfe0","#e0e1df"];
        pane(0,1.4025,.055,sill,length-.04,.02,.004);
        for(let p=-length/2+1.7;p<length/2-.6;p+=3.1){
          pane(p,2.2,.9,["#9eb3bf",shade?"#9bb1bd":"#bacad3","#cde0eb"],2.1,.025);
          for(const y of [2.11,3.11])pane(p,y,.08,sill,2.2,.05,.012);
        }
      }else if(nav){
        // Project the cuboid onto the ground opposite the room's key light.
        const l=a-w/2,r=a+w/2,p=b-d/2,q=b+d/2,u=5*h/12,v=h/12;
        face([[l,0,p],[r,0,p],[r+u,0,p+v],[r+u,0,q+v],[l+u,0,q+v],[l,0,q]],"#1a324d66",null,20);
        box(a,b,w,d,h,["#44667d","#607f92","#799cb0"]);
        // MovementScene puts the top of this inset strip flush with cover.
        box(a,b,.93*w,.11,.016,gold,h-.016);
      }else{
        box(a,b,w,d,h,h>1.9?stone:h<1?trim:crate);
        box(a,b,w+.02,d+.02,min(.16,h*.2),trim);
        if(h>2)box(a,b,w+.025,d+.025,h*.31,wall,h*.29);
        box(a,b,w+.014,d+.014,.06,h>1.9?white:gold,h-.1);
      }
    }
  }
  function vehicle(){
    const paint=lane?["#ffcc61","#c58329","#ffe39c"]:["#7ccada","#4e8bad","#9fe4f3"];
    if(drive){
      // CountryDriveScene, car_sport. Scale its 1.3 × 2.55 × 1.1 bounds
      // to the scene's 0.44 height. Keep a procedural box silhouette.
      const part=(u,v,l,w,h,colors,y)=>box(x+u*fx+v*rx,z+u*fz+v*rz,l,w,h,colors,.101+y,yaw);
      part(0,0,1.02,.52,.09,trim,.06);
      part(0,0,1.02,.52,.13,paint,.15);
      part(0,0,.52,.47,.12,stone,.28);
      part(0,0,.43,.45,.04,paint,.4);
      for(const i of [-1,1]){
        for(const j of [-1,1])part(i*.264,j*.17,.24,.14,.24,black,0);
        part(-.44,i*.1,.03,.035,.095,black,.28);
      }
      part(-.44,0,.095,.44,.03,paint,.33);
      part(-.515,0,.015,.13,.04,white,.09);
      return;
    }
    // Lane Drive's camera mirrors x. Apply steering to the visible
    // hatchback while keeping the logical collision footprint unchanged.
    const steer=s.steer??0, turn=.12*steer, roll=-.02*steer;
    function tilt(u,h,d){
      const a=u*cos(roll)-h*sin(roll);
      return [x+a*cos(turn)+d*sin(turn),.105+u*sin(roll)+h*cos(roll),z+d*cos(turn)-a*sin(turn)];
    }
    function panel(u,h,d,w,high,deep,colors){
      const corners=y=>[[-1,-1],[1,-1],[1,1],[-1,1]].map(([i,j])=>tilt(u+i*w/2,y,d+j*deep/2));
      const bottom=corners(h),top=corners(h+high);
      for(let i=0;i<4;i++){
        const j=(i+1)%4;
        face([bottom[i],bottom[j],top[j],top[i]],colors[i%2]);
      }
      face(top,colors[2]);
    }
    const bumper=["#545572","#727287","#9292a4"], glass=["#6b5f71","#5c5666","#a3abb7"];
    floor(x,z,1.02,1.58,"#112a3030",15,.106);
    for(const i of [-1,1])for(const j of [-1,1])panel(.366*i,0,.445*j,.148,.29,.31,black);
    panel(0,.08,0,.872,.125,1.5,bumper);
    panel(0,.205,0,.86,.165,1.49,paint);
    panel(0,.37,-.08,.76,.18,.97,glass);
    panel(0,.55,-.08,.73,.07,.93,paint);
    panel(0,.063,-.764,.224,.087,.04,white);
    for(const i of [-1,1]){
      panel(i*.39,.27,-.746,.085,.114,.047,red);
      panel(i*.35,.36,-.56,.047,.2,.06,paint);
    }
  }
  function figure(a,b,y,angle,scale,colors,moving,pose) {
    const k=scale, gait=moving?.16*sin(s.ticks*.28):0;
    for(const i of [-1,1]){
      const limb=(u,v,w,h,height,color)=>box(a+k*(u*cos(angle)-v*sin(angle)),b+k*(u*sin(angle)+v*cos(angle)),w*k,w*k,h*k,color,y+height*k,angle);
      limb(i*gait,i*.13,.2,.63,0,black);
      if(i===1&&(pose==="windup"||pose==="active")){
        const reach=pose==="windup"?-.12:.42;
        limb(reach,.32,.16,.55,pose==="windup"?1.12:.9,colors);
        limb(reach+.1,.32,.19,.16,pose==="windup"?1.59:1.08,black);
      }else limb(-i*gait,i*.32,.16,.55,.64,colors);
    }
    box(a,b,.35*k,.48*k,.63*k,colors,y+.56*k,angle);
    box(a,b,.36*k,.37*k,.4*k,black,y+1.21*k,angle);
    box(a+.185*k*cos(angle),b+.185*k*sin(angle),.025*k,.3*k,.08*k,gold,y+1.39*k,angle);
  }
  // Player-1 base_3d_navigate_chase/game.js places the sun at (3,14,6).
  // Project contact and upper-body shadows onto the street separately
  // from the depth-tested body pass.
  function chaseShadow(a,b,heading,moving){
    for(const [h,r,stretch] of [[.22,.095,.06],[.61,.134,.137],[1.056,.145,.045]]){
      const lean=moving?.032*h:0;
      const dx=a+lean*cos(heading)-3*h/14,dz=b+lean*sin(heading)-6*h/14;
      for(const k of [1.14,1,.86]){
        const rim=Array.from({length:18},(_,i)=>{
          const u=k*r*cos(i*PI/9),v=k*(r+stretch)*sin(i*PI/9);
          return [dx+(.894*u+.447*v),.011,dz+(.894*v-.447*u)];
        });
        face(rim,"#3c322710",null,16);
      }
    }
  }
  // The chase controller tracks each runner's actual displacement.
  // Rounded procedural shapes and a distance-based gait keep the two
  // silhouettes distinct through wall slides and optical camera turns.
  function runner(a,b,angle,moving,stride,player){
    const ca=cos(angle),sa=sin(angle);
    const world=(u,v,h)=>[a+u*ca-v*sa,h,b+u*sa+v*ca];
    const skin=["#ae5942","#bb6448","#dc7856"],hair=["#130b12","#1a0e15","#29161a"];
    const shirt=player?["#bbbec1","#dddedf","#fffefd"]:["#9f3025","#be412e","#d94d36"];
    const trousers=player?["#bbbec1","#dddedf","#fffefd"]:["#172c41","#1e3b53","#27435a"];
    const shoes=player?["#a8adb5","#c3c5c9","#d2d4d8"]:["#54818b","#72a0a8","#a7c7c7"];
    // Both native visual rigs expose a 20/30 s run cycle and 32/30 s idle cycle.
    const t=(stride??0)*2*PI/(1000*20/30);
    const step=moving?(player?cos(t+.28):sin(t)):0;
    const rise=moving?(player?-.018-.018*sin(t)**2:-.025-.035*Math.abs(sin(t))):.004*sin(s.ticks*PI/32);
    // For white fabric, shade the sloped surfaces in world space. A turn
    // relative to the key light changes the contrast against the paving.
    function fabric(p,q,r){
      const ux=q[0]-p[0],uy=q[1]-p[1],uz=q[2]-p[2];
      const vx=r[0]-p[0],vy=r[1]-p[1],vz=r[2]-p[2];
      const nx=vy*uz-vz*uy,ny=vz*ux-vx*uz,nz=vx*uy-vy*ux;
      const incidence=max(0,(3*nx+14*ny+6*nz)/(hypot(nx,ny,nz)*hypot(3,14,6)||1));
      // Reduce the direct component for fabric beneath the torso.
      const energy=p[1]<.46?.73:1.12;
      const c=min(234,Math.round(187*Math.sqrt(1+energy*incidence)));
      return "#"+(c*65536+min(255,c+3)*256+min(255,c+6)).toString(16);
    }
    function loft(color,levels,side=0){
      const ring=([u,h,d,w])=>Array.from({length:10},(_,j)=>
        world(u+d*cos(j*PI/5),side+w*sin(j*PI/5),h));
      let prev=ring(levels[0]);
      face(prev,color[0]);
      for(const station of levels.slice(1)){
        const next=ring(station);
        for(let i=0;i<10;i++){
          const j=(i+1)%10;
          const paint=player&&(color===shirt||color===trousers)
            ?fabric(prev[i],prev[j],next[i]):color[i<3?2:i<7?1:0];
          face([prev[i],prev[j],next[j],next[i]],paint);
        }
        prev=next;
      }
      face(prev,player&&color===shirt?"#d2d4d8":color[2]);
    }
    const lean=moving?.025:0;
    const sole=player?["#171922","#23252d","#2b2f36"]:["#934e16","#b3652c","#c7833d"];
    for(const side of [-1,1]){
      const f=side*step;
      if(player){
        // Stance, push-off and recovery. The ankle travels behind the
        // knee and rotates the outsole toward the camera on push-off.
        const phase=moving?-side*sin(t+.28):0;
        const ankle=moving?.295*f-.115:.032*side-.082;
        const toe=moving?1.55*max(0,-f)+.36*max(0,phase):0;
        const up=max(.021+.093*sin(toe),.021+.157*max(0,phase)+.07*max(0,f));
        const knee=-.009+.122*f+.071*max(0,phase);
        const lateral=.069*side;
        loft(trousers,[[ankle,up+.051,.042,.038],[knee,.265+rise+.06*max(0,f),.058,.054],
          [-.054,.491+rise,.072,.062]],lateral);
        const solePoint=(u,v,h)=>world(ankle+.024+u*cos(toe)+h*sin(toe),
          lateral+v,up-u*sin(toe)+h*cos(toe));
        const tread=(h,r,w)=>Array.from({length:12},(_,i)=>solePoint(r*cos(i*PI/6),w*sin(i*PI/6),h));
        const base=tread(-.018,.09,.047), rim=tread(0,.093,.048), top=tread(.058,.084,.046);
        face(base,sole[0]);face(top,shoes[1]);
        for(let i=0;i<12;i++){
          const j=(i+1)%12;
          face([base[i],base[j],rim[j],rim[i]],sole[1]);
          face([rim[i],rim[j],top[j],top[i]],shoes[2]);
        }
        // Elbows swing opposite the knees. During recovery the forearm
        // folds forward and the fist rises toward the shoulder.
        const swing=moving?(.5-.5*f):0;
        const wrist=moving?-.146+.364*swing:-.043;
        const wristY=.462+rise+.151*swing;
        const sleeve=(.188-.039*swing)*side;
        const elbow=moving?-.148+.21*swing:-.041;
        loft(shirt,[[elbow,.599+rise,.041,.039],[lean,.738+rise,.053,.046],[lean,.778+rise,.033,.03]],sleeve);
        const cuff=["#095b57","#0c7661","#148266"];
        const joint=(u,h,r)=>[u,h,r,r];
        const du=wrist-elbow,dh=wristY-.61-rise,n=hypot(du,dh)||1;
        const section=(u,h,r)=>Array.from({length:10},(_,j)=>{
          const radial=r*cos(j*PI/5);
          return world(u+dh*radial/n,sleeve+r*sin(j*PI/5),h-du*radial/n);
        });
        const end=section(wrist,wristY,.036),start=section(elbow,.61+rise,.044);
        for(let i=0;i<10;i++){
          const j=(i+1)%10;
          face([start[i],start[j],end[j],end[i]],fabric(start[i],start[j],end[i]));
        }
        loft(cuff,[joint(wrist,wristY-.019,.038),joint(wrist,wristY+.012,.038)],sleeve);
        const finger=wrist+.037*swing, palm=wristY-.043+.072*swing;
        loft(skin,[joint(finger,palm-.044,.024),joint(finger,palm,.041),joint(finger,palm+.044,.031)],sleeve);
        continue;
      }
      const foot=.18*f-.025, heel=.024+.16*max(0,-f), hand=-.2*f+lean;
      loft(trousers,[[foot,heel+.064,.046,.042],[.09*f+.038,.284+rise,.064,.055],[0,.51+rise,.073,.064]],side*.065);
      loft(sole,[[foot+.022,heel-.016,.089,.052],[foot+.022,heel,.092,.053]],side*.065);
      loft(shoes,[[foot+.022,heel,.09,.052],[foot+.022,heel+.052,.092,.052],[foot,heel+.094,.052,.042]],side*.065);
      if(moving&&f<0)loft(sole,[[foot-.055,heel,.021,.05],[foot-.045,heel-.115*f,.019,.046]],side*.065);
      const lift=.17*Math.abs(f);
      loft(shirt,[[hand,.485+rise+lift,.035,.035],[hand*.5-.024,.621+rise,.047,.046],[lean,.78+rise,.052,.045]],side*.167);
      loft(skin,[[hand,.412+rise+lift,.028,.029],[hand,.461+rise+lift,.042,.041],[hand,.506+rise+lift,.031,.032]],side*.167);
    }
    const hip=player?-.054:0;
    loft(shirt,[[hip,.46+rise,.089,.113],[lean,.752+rise,.098,.144],[lean,.81+rise,.079,.101]]);
    if(player)loft(sole,[[hip,.45+rise,.097,.126],[hip,.468+rise,.097,.126]]);
    loft(skin,[[lean,.78+rise,.056,.058],[lean,.89+rise,.062,.063],
      [lean+.018,.914+rise,.091,.104],[lean,.996+rise,.132,.131],[lean,1.078+rise,.123,.126]]);
    if(player)loft(hair,[[lean-.048,.905+rise,.078,.089],[lean-.041,.967+rise,.112,.134],
      [lean-.021,1.055+rise,.145,.147],[lean-.005,1.134+rise,.166,.153],
      [lean-.007,1.186+rise,.137,.137],[lean,1.2+rise,.086,.084]]);
    else loft(hair,[[lean-.055,.908+rise,.08,.092],[lean-.048,1.012+rise,.106,.14],
      [lean-.009,1.09+rise,.142,.14],[lean-.007,1.166+rise,.124,.129],[lean,1.2+rise,.069,.066]]);
    for(const side of [-1,1]){
      const [u,h,v]=world(lean+.134,side*.053,1.013+rise);
      box(u,v,.021,.016,.025,hair,h,angle);
    }
  }
  function meleeFighter(e,player){
    // Player-1 base_3d_melee_arena/scene.js samplePose (MIT). Keep the
    // attack clock, hand side, relative size and dodge lean. The arm and
    // blade below are procedural solids, independent of the authored rig.
    const k=player?1:e.radius/.38, angle=player?yaw:e.heading, ca=cos(angle), sa=sin(angle);
    const state=player?e.attack_state:e.combat_state;
    const durations=player?{windup:.045,active:.03,recovery:.075}:
      {windup:e.windup,active:.16,recovery:e.recovery};
    const progress=durations[state]?min(1,max(0,1-e.phase/durations[state])):0;
    const dodge=player&&e.dodge>0,hurt=player?e.stagger>0:state==="stagger";
    const lean=dodge?.28:hurt?-.1:0;
    const body=player?["#24304b","#192440","#384662"]:["#646993","#515879","#9b9fc1"];
    const pants=player?["#bd7958","#91482d","#dd9974"]:black;
    const glove=player?["#299a6d","#167050","#44be8a"]:["#693c99","#4b2a78","#9974c1"];
    const steel=["#838eb0","#66759d","#b7c4db"];
    function world(u,v,h){
      const f=u*cos(lean)+h*sin(lean);
      return [e.x+k*(ca*f-sa*v),k*(h*cos(lean)-u*sin(lean)),e.z+k*(sa*f+ca*v)];
    }
    function part(u,v,h,w,d,b,colors){
      const [a,y,c]=world(u,v,h);
      box(a,c,w*k,d*k,b*k,colors,y,angle);
    }
    // Raise the blade from a low guard, pass overhead and follow through.
    // Pitch is measured forward from the local vertical. Use actual phase
    // time so short decisions and the slower enemy slash stay distinguishable.
    let reach=.38,lift=1.15,swing=0;
    if(dodge){reach=.24;lift=.89;swing=.32}
    else if(hurt){reach=.19;lift=.79;swing=1.12}
    else if(state==="windup"){
      reach=.18-.2*progress**5;lift=.34+progress;
      swing=2.16-2.94*progress;
    }else if(state==="active"){
      const t=progress**5;
      reach=-.035+.73*t;lift=1.37+.2*sin(progress*PI)-.53*t;
      swing=-.75-.42*sin(progress*PI)+1.36*t;
    }else if(state==="recovery"){
      reach=.7-.72*progress;lift=.66+.19*(1-progress)**3;
      swing=.6+1.08*progress*(1.5-.5*progress);
    }
    const suit=hurt?gold:body;
    const stride=dodge?.36:state==="active"?.11:0;
    for(const side of [-1,1]){
      part(stride*side,side*.115,dodge?.23:0,dodge?.64:.31,.22,dodge?.25:.51,pants);
    }
    part(0,0,.5,.31,.48,.57,suit);
    part(0,0,1.07,.5,.5,.05,glove);
    part(0,0,1.12,.49,.5,.52,suit);
    part(.245,0,1.24,.02,.36,.09,glove);
    part(0,-.35,.48,.22,.22,.54,suit);
    part(0,-.35,.41,.22,.22,.12,glove);
    // A tapered prism spans each pair of stations. All surfaces are
    // depth-tested with fighters and cover, including an edge-on blade.
    function ring(f,h,w,d,a,side=.245){
      return [[-1,-1],[1,-1],[1,1],[-1,1]].map(([i,j])=>
        world(f+i*d*cos(a),side+j*w,h-i*d*sin(a)));
    }
    function link(p,q,palette){
      for(let i=0;i<4;i++){
        const j=(i+1)%4;
        face([p[i],p[j],q[j],q[i]],palette[i%3]);
      }
      face(q,palette[2]);
    }
    const elbow=ring(reach*.4,min(1.22,lift-.22),.11,.11,.6,.35);
    link(ring(0,1,.11,.11,0,.35),elbow,suit);
    link(elbow,ring(reach,lift,.09,.09,swing),suit);
    part(reach,.245,lift-.08,.17,.17,.16,glove);
    function blade(t,w,d){
      return ring(reach+t*sin(swing),lift+t*cos(swing),w,d,swing);
    }
    link(blade(-.1,.028,.03),blade(.16,.028,.03),black);
    link(blade(.09,.094,.036),blade(.145,.094,.036),trim);
    const bevel=blade(.69,.05,.03);
    link(blade(.145,.05,.03),bevel,steel);
    link(bevel,blade(.785,.002,.006),steel);
  }
  function sparringPartner(e) {
    // Separate the blade and helmet so nearby cover can occlude either.
    const k=e.scale,angle=e.heading,cloaked=e.archetype==="hopper";
    const steel=["#7b87a6","#5c6784","#949cb1"],leather=["#2f3244","#202434","#43485c"];
    const skin=["#b79770","#977657","#c5a783"],visor=["#cacbd1","#b2b6bf","#e4e5ea"];
    const suit=e.combat_state==="stagger"?gold:cloaked?leather:steel;
    const band=e.archetype==="duelist"?["#bc2a4b","#9b0032","#fa6375"]:["#8256b8","#6133a0","#a28ab8"];
    function part(u,v,y,w,d,h,colors){
      box(e.x+k*(u*cos(angle)-v*sin(angle)),e.z+k*(u*sin(angle)+v*cos(angle)),
        w*k,d*k,h*k,colors,e.y+y*k,angle);
    }
    const moving=e.locomotion_state!=="hold"&&e.combat_state==="ready";
    const step=moving?.13*sin(s.ticks*.26):0;
    for(const i of [-1,1]){
      part(i*step,i*.12,0,.28,.23,.61,suit);
      part(i*step,i*.12,.09,.29,.235,.075,leather);
      if(!cloaked)part(i*step,i*.12,.35,.29,.235,.11,band);
      part(0,i*.34,.63,.235,.22,.53,suit);
      part(0,i*.34,.83,.24,.225,.1,cloaked?skin:band);
    }
    part(0,0,.56,.31,.47,.62,suit);
    part(0,0,.56,.32,.475,.05,leather);
    part(0,0,1.17,.445,.46,.47,suit);
    if(cloaked)part(.225,0,1.30,.02,.36,.24,skin);
    else{
      part(.225,0,1.50,.02,.15,.14,band);
      part(.16,0,.78,.03,.18,.18,band);
    }
    for(const i of [-1,1])part(.24,i*.12,1.36,.035,.075,.067,cloaked?leather:visor);
    const strike=e.combat_state==="active", raised=e.combat_state==="windup";
    const arm=strike?.62:raised?.03:.36, hand=raised?1.37:1.01;
    part(arm,.34,hand,.43,.29,.28,suit);
    part(arm+.05,.25,hand+.09,.1,.18,.12,leather);
    if(strike)part(arm+.5,.25,hand+.12,1,.08,.095,steel);
    else{
      part(arm+.05,.25,hand+.18,.05,.09,.57,steel);
      part(arm+.05,.25,hand+.75,.04,.05,.075,steel);
    }
  }
  const markers=[];
  if(car) {
    vehicle();
    if(lane){
      // CoastHighwayScene.build/sync (Player-1 MIT). Constant track
      // geometry follows the player, while dashes and posts scroll.
      const scroll=s.distance*.018, loop=t=>z-12+((t-scroll)%126+126)%126;
      const edge="#e4e1da",rail=["#63707f","#44586a","#97a5af"];
      floor(-72,z+36,130,128,"#7eb1bb",110,-.14);
      floor(-3.5,z+47,9,150,"#d4c8af",105,.002);
      floor(0,z+51,8.7,126,"#828783",100,.061);
      floor(0,z+51,7.2,126,"#455266",95,.101);
      for(const side of [-1,1]){
        floor(side*3.5,z+51,.08,126,edge,70,.116);
        box(side*4.12,z+51,.07,126,.18,rail,.24);
        box(side*4.12,z+51,.075,126,.028,white,.206);
        for(let j=0;j<45;j++){
          box(side*4.12,loop(j*2.8),.08,.075,.35,rail,.025);
          box(side*4.065,loop(j*2.8),.024,.09,.04,white,.32);
        }
      }
      box(-5.9,z+51,.3,126,.38,stone);
      box(-5.9,z+51,.34,126,.04,white,.38);
      for(let j=0;j<63;j++)for(const offset of [-1.8,0,1.8])
        box(offset,loop(2*j),.075,1.1,.016,["#b2b0a9","#b5b3af",edge],.107);
      // The default coast's scrolling landmarks. Use only authored
      // placement and heights, with independently generated silhouettes.
      function crown(a,b,h,r,y,colors){
        const base=i=>[a+r*cos(i*PI/4),y,b+r*sin(i*PI/4)];
        for(let i=0;i<8;i++)
          face([base(i),base(i+1),[a,y+h,b]],colors[i%colors.length]);
      }
      const trunk=["#766044","#715b44","#927758"];
      const pine=["#274836","#33543f","#436347"],frond=["#5e863f","#6c914d","#7d9855"];
      for(let i=0;i<12;i++){
        const a=-5.05-i%2*.17,b=loop(i*10.5),h=2.8+i%3*.24;
        box(a,b,.14,.14,h,trunk);
        for(let j=0;j<7;j++){
          const t=i*1.7+j*2*PI/7;
          const leaf=(u,v,y)=>[a+u*cos(t)-v*sin(t),h+y,b+u*sin(t)+v*cos(t)];
          const l=leaf(.56,-.14,0),r=leaf(.56,.14,0);
          face([leaf(0,0,-.05),l,r],frond[j%3]);
          face([l,r,leaf(.91,.06,-.38),leaf(.91,-.06,-.38)],frond[(j+1)%3]);
        }
        const X=9+i%3*1.5,Z=loop(i*10.5+3.8),H=3+i%4*.4;
        box(X,Z,.19,.19,.72*H,trunk);
        for(let j=0;j<4;j++)crown(X,Z,H*.27,H*(.245-j*.035),H*(.19+j*.18),pine);
      }
      for(let i=0;i<5;i++){
        const a=4.8,b=loop(i*25.2);
        box(a,b,.082,.082,2.26,rail);
        box(a-.24,b,.56,.12,.08,rail,2.22);
        box(a-.46,b,.21,.11,.055,white,2.18);
      }
      for(let i=0;i<3;i++){
        const b=loop(17+42*i);
        box(4.8,b,.05,.05,.84,rail);
        box(4.8,b,.37,.05,.3,gold,.7);
        const X=15+i*1.7,Z=loop([30,80,122][i]);
        box(X,Z,3.9,4.6,2.2,stone);
        box(X,Z,4.1,4.8,.18,["#2a6a55","#2d7157","#459e75"],2.2);
        box(X,Z,2.5,4.3,.62,["#4d9272","#3b855f","#61b283"],2.38);
        for(const t of [-1.4,0,1.4])box(X-1.96,Z+t,.05,.8,.8,trim,1);
      }
      for(let i=0;i<7;i++){
        const X=34+i%2*9,Z=loop(18*i),h=7+i%3*2;
        const hill=(j,k)=>{
          const t=k*PI/12,r=16*cos(t);
          return [X+r*cos(j*PI/6),-2.8+h*sin(t),Z+r*sin(j*PI/6)];
        };
        for(let j=0;j<12;j++)for(let k=1;k<6;k++)
          face([hill(j,k),hill(j+1,k),hill(j+1,k+1),hill(j,k+1)],["#61795a","#6c8363","#7e9373","#889e7d","#92a888"][k-1]);
      }
      for(const coin of s.coins){
        const {x:a,z:b,spin}=coin;
        // The scene animates height by persistent coin id. The serialized
        // text observation uses a different list-index based approximation.
        const y=.72+.025*sin(s.ticks*.1+Number(coin.id.slice(5)));
        const c=cos(spin),d=sin(spin),r=.31;
        const point=(u,v,t)=>[a+u*c-t*d,y+v,b+u*d+t*c];
        const arc=(j,radius,t)=>point(radius*cos(j*PI/16),radius*sin(j*PI/16),t);
        const ground=(j,k)=>[a+r*k*cos(j*PI/12),.113,b+r*k*sin(j*PI/12)];
        for(let j=0;j<24;j++)face([ground(j,.8),ground(j,1.12),ground(j+1,1.12),ground(j+1,.8)],"#ffc83a54",null,30);
        // The cylinder's side stays visible even at grazing angles. Its
        // two faces, raised rims and stamps share the car's depth buffer.
        const side=(oz-b)*c-(ox-a)*d<0?-1:1;
        const disk=Array.from({length:32},(_,j)=>arc(j,r,side*.0375));
        const back=Array.from({length:32},(_,j)=>arc(j,r,-side*.0375));
        face(disk,"#cdb35b");
        for(let j=0;j<32;j++){
          const k=(j+1)%32;
          face([disk[j],disk[k],back[k],back[j]],j<16?"#d6bf69":"#b69844");
          const band=(i,t)=>arc(i,.81*r+t*.024,side*.05);
          face([band(j,-1),band(j,1),band(k,1),band(k,-1)],j<16?"#fff1bf":"#ead9a1");
        }
        face([[-1,-1],[1,-1],[1,1],[-1,1]].map(([i,j])=>point(i*.0225,j*.575*r,side*.0495)),"#fff0b8");
      }
    } else {
      // Same nine Catmull–Rom chords per segment as threed/drive.py.
      const [phase,amp,width=43,depth=26,waves=1.35]=s.road,step=(width-5.35)/9;
      const control=i=>{
        const a=i<0?1.2:4+i*step;
        return [a,depth/2+amp*sin((a-1.2)/(width-2.55)*2*PI*waves+phase)];
      };
      // Upstream constructs ten-segment chunks, including a new dash phase
      // and a shared analytic tangent at each boundary.
      const chunk=u=>max(0,Math.floor(((u-4)/step+1)/10));
      const path=[],start=chunk(x-100)*10-1,end=chunk(x+100)*10+9;
      const tangent=i=>{
        const [a,b]=control(i-1),[c,d]=control(i+1);
        return atan2(d-b,c-a);
      }
      for(let i=start;i<end;i++){
        const points=[-1,0,1,2].map(k=>control(i+k));
        for(let j=0;j<9;j++){
          const t=j/9;
          path.push([0,1].map(axis=>{
            const [a,b,c,d]=points.map(p=>p[axis]);
            return b+.5*t*(c-a+t*(2*a-5*b+4*c-d+t*(3*(b-c)-a+d)));
          }));
        }
      }
      path.push(control(end));
      const normals=path.map((p,j)=>{
        const [a,b]=path[max(0,j-1)],[c,d]=path[min(path.length-1,j+1)];
        const t=j%90===0?tangent(start+j/9):atan2(d-b,c-a);
        return [-sin(t),cos(t)];
      });
      const strip=(j,w,y)=>[path[j][0]+w*normals[j][0],y,path[j][1]+w*normals[j][1]];
      const bands=[[1.42,.058,"#d1c6aa",95],[1.29,.076,"#223348",94],[1.15,.098,"#4f5a67",93]];
      if(start===-1)for(const [r,y,color,layer] of bands){
        face(Array.from({length:32},(_,i)=>[path[0][0]+r*cos(i*PI/16),y-.001,path[0][1]+r*sin(i*PI/16)]),color,null,layer);
      }
      let traveled=0,dash=.45,post=.12;
      for(let j=0;j<path.length-1;j++){
        if(j%90===0){traveled=0;dash=.45;post=.12}
        const [a,b]=path[j],dx=path[j+1][0]-a,dz=path[j+1][1]-b,len=hypot(dx,dz),t=atan2(dz,dx);
        const depth=view([a,0,b])[2],visible=depth>0&&depth<90;
        if(visible){
          const band=(u,v,y,color,layer)=>face([strip(j,u,y),strip(j,v,y),strip(j+1,v,y),strip(j+1,u,y)],color,color,layer);
          for(const [r,y,color,layer] of bands)band(-r,r,y,color,layer);
          for(const side of [-1,1]){
            const inner=side*1.205,outer=side*1.275;
            band(side*1.048,side*1.092,.101,"#ebeae3",85);
            band(inner,outer,.29,"#c2c8c9",0);
            for(const k of [inner,outer])
              face([strip(j,k,.19),strip(j+1,k,.19),strip(j+1,k,.29),strip(j,k,.29)],"#788394");
          }
        }
        for(;dash<=traveled+len;dash+=.9)if(visible){
          const u=(dash-traveled)/len;
          box(a+u*dx,b+u*dz,.43,.033,.014,["#ccba92","#ccba92","#f0e0b5"],.101,t);
        }
        for(;post<=traveled+len;post+=1.15)if(visible){
          const u=(post-traveled)/len;
          for(const side of [-1,1])
            box(a+u*dx-side*1.24*sin(t),b+u*dz+side*1.24*cos(t),.052,.052,.27,trim,.095,t);
        }
        traveled+=len;
      }
      const [[a,b],[u,v]]=s.checkpoint;
      // Infer route progress from the public checkpoint geometry. Score,
      // reward and other training metadata stay outside the RGB camera.
      const active=Math.round(((a+u)/2-4)/step);
      for(let i=start+1;i<=end;i++){
        const [px,pz]=control(i),t=tangent(i);
        if(view([px,0,pz])[2]>90)continue;
        const color=i===active?"#fff1c8":i<active?"#557765":"#a9b7ad";
        const material=[color,color,color];
        box(px,pz,.14,2.66,.012,material,.111,t);
        for(const side of [-1,1]){
          const gx=px-side*1.33*sin(t),gz=pz+side*1.33*cos(t);
          box(gx,gz,.045,.035,.82,black,.105,t);
          box(gx,gz,.025,.12,.52,material,.355,t);
        }
      }
      markers.push([(a+u)/2,1.1,(b+v)/2,"GATE "+(active+1),mint]);
    }
  }
  if(avatar&&s.melee)meleeFighter(s,true);
  if(chase){
    // Soft contact shadows stay on the ground under the moving figures.
    if(avatar)chaseShadow(x,z,s.player_heading??yaw,s.player_moving);
    const [a,b]=s.target;
    for(const k of [1,.84,.68]){
      const rim=Array.from({length:14},(_,i)=>[a+.19+k*.235*cos(i*PI/7),.011,b+.085+k*.16*sin(i*PI/7)]);
      face(rim,"#3c322715",null,16);
    }
  }
  if(avatar&&chase)runner(x,z,s.player_heading??yaw,s.player_moving,s.player_stride_ms,true);
  const targets=s.enemies||[];
  for(const e of targets){
    const armor=["#806ca1","#655484","#cebeef"];
    if(s.spear)sparringPartner(e);
    else if(s.melee)meleeFighter(e,false);
    else figure(e.x,e.z,depot?0:e.y,e.heading??yaw+PI,e.scale||.9,e.combat_state==="stagger"?gold:armor,
      e.combat_state==="approach"||depot,e.combat_state);
    const label=depot?"PATROL":e.combat_state.toUpperCase()+"   "+e.health+"/3";
    markers.push([e.x,(depot?0:e.y)+1.84*(e.scale||.9),e.z,label,e.combat_state==="windup"?amber:"#fff2dd"]);
  }
  for(const p of s.projectiles||[])box(p.x,p.z,.14,.14,.14,p.owner==="player"?gold:red,p.y);
  if(chase||nav){
    const [a,b]=s.target||s.goal;
    if(chase)runner(a,b,s.target_visual_heading??s.heading,s.target_moving,s.target_stride_ms,false);
    else {
      const theta=atan2(x-a,z-b),nx=sin(theta),nz=cos(theta);
      // Geometry matters here: the marker's bright base can remain visible
      // through the edge of the frame after the cloth has gone out of view.
      // Approximate the original emissive material with a diffuse gradient
      // and grazing reflection. Endpoints are sRGB samples of the material
      // in the native room. Light direction follows the upstream rig.
      function tint(c,d,t){
        const channel=v=>Math.round(v).toString(16).padStart(2,'0');
        return "#"+c.map((v,i)=>channel(v+(d[i]-v)*min(1,max(0,t)))).join("");
      }
      function frustum(y,h,r,R,palette,segments=20,cap=true){
        // Cylinder vertices rotate with the marker, including the joint
        // between the two rings where the cap meets the mast.
        const angle=i=>PI/2-theta+2*PI*i/segments;
        const ring=(v,radius)=>Array.from({length:segments},(_,i)=>[a+radius*cos(angle(i)),v,b+radius*sin(angle(i))]);
        const base=ring(y,r),top=ring(y+h,R);
        for(let i=0;i<segments;i++){
          const j=(i+1)%segments;
          let side=palette[1];
          if(palette===teal){
            const t=angle(i+.5),slope=(r-R)/h;
            const light=(12*slope-5*cos(t)-sin(t))/(hypot(5,12,1)*hypot(1,slope));
            side=tint([151,218,204],[200,237,228],light);
          }
          face([base[i],base[j],top[j],top[i]],side);
        }
        if(!cap)return;
        if(R>0 && palette===teal && y<1){
          const v=oy-y-h,center=[a,y+h,b];
          // Sample the view direction over the cap instead of making an
          // entire partially clipped marker flip brightness at once.
          for(let i=0;i<segments;i++){
            const p=top[i],q=top[(i+1)%segments];
            const cx=(a+p[0]+q[0])/3,cz=(b+p[2]+q[2])/3;
            const angle=v/hypot(ox-cx,v,oz-cz);
            face([center,p,q],tint([198,235,228],[205,241,228],(1-angle)**5));
          }
          // Shadow of the pole on the cap, offset away from the key light.
          face([[a,y+h+.001,b-.045],[a+.36,y+h+.001,b+.027],[a+.36,y+h+.001,b+.117],[a,y+h+.001,b+.045]],"#b1e4d8");
        }else if(R>0)face(top,palette[2]);
      }
      frustum(0,.13,.59,.46,[ink,ink,"#213950"]);
      frustum(.13,.07,.44,.38,teal);
      frustum(.16,2,.055,.045,["#dddeda","#d3d3d0","#eeeeda"],12);
      for(let i=-4;i<4;i++){
        const half=PI/8, r=.085;
        frustum(2.19+r*sin(i*half),r*(sin((i+1)*half)-sin(i*half)),r*cos(i*half),r*cos((i+1)*half),teal,12,false);
      }
      // MovementScene overlays two thin stripes and two forward hems on
      // continuous cloth. These depth offsets affect grazing views.
      function cloth(y,height,offset,color){
        function point(i,h){
          const u=1.12*i/12,wave=sin(5.4*u)*u*.13+offset;
          return [a+(u+.03)*nz+wave*nx,h,b-(u+.03)*nx+wave*nz];
        }
        const low=y-height/2,high=y+height/2;
        for(let i=0;i<12;i++)
          face([point(i,low),point(i+1,low),point(i+1,high),point(i,high)],color);
      }
      cloth(1.8,.62,0,teal[0]);
      cloth(1.8,.13,.006,"#d0cfcd");
      cloth(1.8,.13,-.006,"#d0cfcd");
      cloth(2.095,.03,.012,ink);
      cloth(1.505,.03,.012,ink);
    }
    markers.push([a,2.1,b,chase?"CATCH":"GOAL",mint]);
  }
  if(s.spear){
    // Player-1 base_3d_duel syncWeapon (MIT). First-person geometry is
    // attached to the camera but still depth-tested against the courtyard.
    const q=min(1,s.charge/.4),frac=d=>max(0,min(1,s.phase/d));
    const reach=s.attack_state==="thrust"?sin(PI*(1-frac(.12))/2):
      s.attack_state==="recovery"?frac(.22)**2:0;
    const tx=.34+q*.09-reach*.13,ty=-.38-q*.035+reach*.05,tz=-.38+q*.18-reach*.45;
    const ax=atan2(-ty,2.15),ay=atan2(tx,2.15),az=-.035-q*.045+s.dodge/.28*.15;
    function handView([u,v,w]){
      // Intrinsic XYZ rotations, then flip camera Z for projection.
      const a=cos(az)*u-sin(az)*v,b=sin(az)*u+cos(az)*v,c=cos(ay)*w-sin(ay)*a;
      return [tx+cos(ay)*a+sin(ay)*w,ty+cos(ax)*b-sin(ax)*c,-tz-sin(ax)*b-cos(ax)*c];
    }
    function join(front,back,colors){
      const a=front.map(handView),b=back.map(handView);
      for(let i=0;i<a.length;i++){
        const j=(i+1)%a.length;
        face([a[i],a[j],b[j],b[i]],colors[i%colors.length],null,0,true);
      }
      for(const ring of [a,b])face(ring,colors[0],null,0,true);
    }
    function block(y,z,w,h,d,colors){
      const ring=t=>[[-w/2,y-h/2,t],[w/2,y-h/2,t],[w/2,y+h/2,t],[-w/2,y+h/2,t]];
      join(ring(z-d/2),ring(z+d/2),colors);
    }
    block(0,-.66,.055,.055,1.32,["#6d3622","#87452e","#a55b39","#a55b39"]);
    const head=(z,w)=>[[-w,0,z],[0,.048,z],[w,0,z],[0,-.048,z]];
    const iron=["#848ea9","#6b7898","#586685","#464e69"];
    join(head(-2.15,.016),head(-1.74,.08),iron);
    join(head(-1.74,.08),head(-1.31,.055),iron);
    for(const rear of [true,false]){
      const wrist=rear?-.18:-.69+q*.04-reach*.035;
      const dx=rear?.33:-.53,dy=rear?-.535:-.495,dz=rear?.38:.45;
      const n=hypot(dx,dy),m=hypot(dx,dy,dz);
      function sleeve(t,r){
        // Orthonormal cross section perpendicular to wrist → elbow.
        return Array.from({length:8},(_,i)=>{
          const a=r*cos(i*PI/4),b=r*sin(i*PI/4);
          return [dx*t-(dy*a+dx*dz*b/m)/n,-.025+dy*t+(dx*a-dy*dz*b/m)/n,wrist+dz*t+n*b/m];
        });
      }
      join(sleeve(0,.083),sleeve(1,.12),["#122e36","#1f3c41","#19353a","#112a2f"]);
      const hide=["#533626","#44291a","#593a29","#372316"];
      block(-.025,wrist,.14,.12,.16,hide);
      block(-.091,wrist+.028,.158,.04,.17,["#805c31","#b69358"]);
      for(let j=-1;j<=1;j++)block(.043,wrist+j*.039,.13,.028,.038,hide);
    }
  }
  // Flat road paint and translucent grids are coplanar. Convex solids
  // crossing one another need per-pixel visibility, not center ordering.
  for(const f of faces.filter(f=>f.layer>0).sort((a,b)=>b.layer-a.layer))poly(f.pixels,f.color,f.edge);
  const frame=ctx.getImageData(0,0,W,H),pixels=frame.data,depth=new Float32Array(W*H);
  const pixelStart=u=>Math.ceil(u-.5);
  for(const {pixels:pts,inverse,color,layer} of faces){
    if(layer>0)continue;
    const rgb=parseInt(color.slice(1),16),ys=pts.map(p=>p[1]);
    const top=max(0,pixelStart(min(...ys))),bottom=min(H,pixelStart(max(...ys)));
    for(let row=top;row<bottom;row++){
      const v=row+.5;
      let left=Infinity,right=-Infinity,L=0,R=0;
      for(let i=0,j=pts.length-1;i<pts.length;j=i++){
        const a=pts[j],b=pts[i];
        if((a[1]>v)===(b[1]>v))continue;
        const t=(v-a[1])/(b[1]-a[1]),u=a[0]+(b[0]-a[0])*t;
        const d=inverse[j]+(inverse[i]-inverse[j])*t;
        if(u<left){left=u;L=d}
        if(u>right){right=u;R=d}
      }
      const start=max(0,pixelStart(left)),end=min(W,pixelStart(right));
      if(start>=end)continue;
      const step=(R-L)/(right-left);
      let d=L+(start+.5-left)*step;
      for(let col=start,k=W*row+col;col<end;col++,k++,d+=step){
        if(d+1e-7<depth[k])continue;
        depth[k]=d;
        pixels[4*k]=rgb>>16;pixels[4*k+1]=rgb>>8&255;pixels[4*k+2]=rgb&255;
      }
    }
  }
  ctx.putImageData(frame,0,0);
  const uiScale=nav?2:1;
  function badge(text,u,v,color="#e6fff9"){
    ctx.save();ctx.translate(u,v);ctx.scale(uiScale,uiScale);
    ctx.font="bold 13px monospace";ctx.textAlign="center";
    const width=ctx.measureText(text).width+22;
    ctx.fillStyle="#0b2035dc";ctx.beginPath();ctx.roundRect(-width/2,-14,width,28,5);ctx.fill();
    ctx.fillStyle=color;ctx.fillText(text,0,5);ctx.restore();
  }
  const publicFrame=canvas.dataset.public==='true';
  if(!publicFrame)for(const [a,h,b,label,color] of markers){
    const p=view([a,h,b]);
    if(p[2]>.2){
      const [u,v]=screen(p);
      if(u>=0&&u<W&&v>=0&&v<H&&depth[Math.floor(v)*W+Math.floor(u)]<=1/max(.08,p[2]-.35))
        badge(label,max(70,min(W-70,u)),max(32,v),color);
    }
  }
  if(!third&&!nav) {
    // Camera-space props encode reload, charge, thrust and sword windup.
    // These visible cues belong to the game. Scores and diagnostic labels
    // remain confined to the interactive viewer.
    ctx.save();ctx.scale(W/960,H/540);
    if(depot){
      ctx.translate(0,110*sin(PI*s.reload/.75)-s.cooldown*160);
      poly([[418,660],[553,372],[613,381],[580,660]],"#203943");
      poly([[578,349],[602,329],[679,399],[646,465]],"#45345f");
      poly([[586,335],[609,332],[688,396],[669,403]],"#9b80cf");
      poly([[604,386],[683,397],[820,660],[646,660]],"#192937");
      poly([[608,393],[651,402],[666,446],[620,434]],"#302943");
      if(s.cooldown>.07)poly([[562,330],[544,296],[580,314],[585,291],[596,333]],amber);
    }else if(s.spear){
      const pct=Math.round(250*s.charge),charged=s.charge>=.4-1e-6;
      const label=s.attack_state==="thrust"?"THRUST":s.attack_state==="recovery"?"RECOVERING":
        charged?"CHARGED":s.charge?"CHARGING":"READY";
      poly([[360,321],[600,321],[605,326],[605,360],[600,365],[360,365],[355,360],[355,326]],
        "rgba(23,42,45,.42)",charged?"#e7c780b3":"#b693588c");
      ctx.fillStyle="#f1e6cd";ctx.font="bold 14px Arial, sans-serif";ctx.textAlign="center";
      ctx.textBaseline="middle";ctx.fillText(label,480,335.5);
      ctx.fillStyle="#101e21";ctx.fillRect(371,348,218,10);
      ctx.lineWidth=1;ctx.strokeStyle="#a58a5b";ctx.strokeRect(371,348,218,10);
      ctx.fillStyle=charged?"#e7c780":"#79b5a5";ctx.fillRect(373,350,214*pct/100,6);
      ctx.fillStyle="rgba(23,42,45,.45)";
      for(let j=1;j<4;j++)ctx.fillRect(372.5+j*53.5,350,1,6);
    }else{
      ctx.translate(736,476);
      ctx.rotate(s.attack_state==="windup"?.41:s.attack_state==="active"?-.82:s.attack_state==="recovery"?-s.phase*9:.12);
      poly([[-34,-49],[-33,-329],[0,-377],[32,-329],[34,-49]],"#6c7899");
      poly([[-34,-49],[-33,-329],[0,-377],[0,-49]],"#9aa9c8");
      poly([[-41,-47],[47,-47],[62,151],[-68,151]],"#684433");
      poly([[-74,-74],[74,-74],[67,-18],[-64,-18]],"#394260");
    }
    ctx.restore();
    if(s.spear){
      ctx.fillStyle="white";ctx.fillRect(W/2-3,H/2-3,6,6);
      ctx.fillStyle="#543722";ctx.fillRect(W/2-2,H/2-2,4,4);
    }else for(const i of [-1,1]){
      line([W/2+i*5,H/2],[W/2+i*14,H/2],"white",2);
      line([W/2,H/2+i*5],[W/2,H/2+i*14],"white",2);
    }
    if(!s.spear){ctx.fillStyle=amber;ctx.fillRect(W/2-2,H/2-2,4,4)}
  }
  if(chase){
    // base_3d_navigate_chase/scene.css uses a six-pixel facing mark.
    const k=W/822;
    ctx.fillStyle="#fff2c8";ctx.fillRect(W/2-3*k,H/2-3*k,6*k,6*k);
    ctx.fillStyle="#263b3b";ctx.fillRect(W/2-2*k,H/2-2*k,4*k,4*k);
  }
  if(s.melee){
    // Player-1 game_shell.css .facing-mark-circle and scene.css opacity.
    ctx.beginPath();ctx.arc(W/2,H/2,5.5*W/822,0,2*PI);
    ctx.strokeStyle="rgba(17,24,39,.3575)";ctx.lineWidth=W/822;ctx.stroke();
  }
  if(!car&&!publicFrame){
    const u=W/uiScale-85,v=85,w=136,k=6;
    ctx.save();ctx.scale(uiScale,uiScale);ctx.beginPath();ctx.roundRect(u-w/2,v-w/2,w,w,10);ctx.clip();
    ctx.fillStyle="#102339db";ctx.fillRect(u-w/2,v-w/2,w,w);
    ctx.fillStyle="#597489";
    for(const [a,b,d,h] of boxes)ctx.fillRect(u+(a-x-d/2)*k,v+(b-z-h/2)*k,max(1,d*k),max(1,h*k));
    for(const [a,,b] of markers){
      ctx.fillStyle=amber;ctx.beginPath();ctx.arc(u+(a-x)*k,v+(b-z)*k,4,0,2*PI);ctx.fill();
    }
    poly([[u+fx*10,v+fz*10],[u-fx*5+rx*6,v-fz*5+rz*6],[u-fx*5-rx*6,v-fz*5-rz*6]],mint);
    ctx.restore();
  }
  const status=drive?(hypot(s.vx,s.vy)*3.6).toFixed(1)+" km/h":lane?"MISSED "+s.missed:
    nav||chase?"DISTANCE "+hypot((s.target||s.goal)[0]-x,(s.target||s.goal)[1]-z).toFixed(1)+" m":
    depot?(s.reload?"RELOADING":"AMMO "+s.magazine_ammo+" / "+s.reserve_ammo):
    s.dodge?"DODGE":s.stagger?"STAGGER":s.spear&&s.held?"CHARGE "+Math.round(s.charge*250)+"%":s.attack_state.toUpperCase();
  if(!publicFrame)badge(status,W/2,H-35*uiScale,mint);
  ctx.restore();
}
