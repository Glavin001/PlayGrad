// Canvas view of PlayGrad's state. Positions and hitboxes come from the port.
function render2D(canvas,s,id){
  const c=canvas.getContext('2d'), {width:w,height:h}=canvas, p=s.player;
  const mint='#77f0ca',amber='#ffd266',red='#ff6862';
  function coin(x,y,r){
    circle(x,y+2,r+2,'#442e24');circle(x,y,r,amber);circle(x,y,r*.69,'#ed9e3a');
    rect(x-r*.13,y-r*.42,r*.26,r*.84,'#fff1b3',2);
  }
  function vehicle(x,y,width,height,angle){
    c.save();c.translate(x,y);c.rotate(angle);
    for(const i of [-1,1])for(const j of [-1,1])
      rect(i*width*.435-width*.1,j*height*.28-height*.1,width*.2,height*.2,'#0d1827',3);
    rect(-width/2,-height/2,width,height,mint,width*.19);
    rect(-width*.39,-height*.22,width*.78,height*.45,'#173553',width*.11);
    rect(-width*.3,-height*.18,width*.6,height*.12,'#63a4ce',2);
    for(const i of [-1,1]){
      rect(i*width*.3-width*.09,-height*.46,width*.18,height*.09,'white',2);
      rect(i*width*.3-width*.12,height*.38,width*.24,height*.08,red,2);
    }
    c.restore();
  }
  c.save();
  backdrop(w,h);
  if(id==='base_2d_drive_lane_collect'){
    for(const x of [265,811]){
      rect(x,0,62,h,'#0f1b31');
      for(let y=s.ticks*8%140-140;y<h;y+=140){
        for(const k of [0,15]){
          line(x+13,y+k+12,x+31,y+k,'#34557a',5);
          line(x+31,y+k,x+49,y+k+12,'#34557a',5);
        }
      }
    }
    rect(357,0,424,h,'#8399b1');rect(369,0,400,h,'#394d65');
    for(let x=469;x<769;x+=100)
      for(let y=s.ticks*8%90-90;y<h;y+=90)rect(x-2,y,4,42,'#bac6d9');
    for(let y=s.ticks*8%90-90;y<h;y+=90)
      for(const x of [357,769])rect(x,y,12,45,'#ff745e');
    for(const e of s.entities)coin(e.x+17,e.y+17,17);
    vehicle(p.x+28,p.y+48,56,96,0);
  }else if(id==='base_2d_drive_planar_wasd'){
    c.beginPath();
    for(const [x,y] of s.route)c.lineTo(x,y);
    c.closePath();c.lineJoin='round';
    for(const [width,color] of [[120,'#a9bad0'],[108,'#415675'],[3,'#9aabc4']]){
      if(width===3)c.setLineDash([16,18]);
      c.lineWidth=width;c.strokeStyle=color;c.stroke();
    }
    c.setLineDash([]);
    for(const [i,e] of s.entities.entries()){
      const dx=-54*Math.sin(e.tangent_angle),dy=54*Math.cos(e.tangent_angle);
      line(e.x-dx,e.y-dy,e.x+dx,e.y+dy,e.active?amber:e.passed?mint:'#7189ac',e.active?9:4);
      if(e.active)label(i+1,e.x+dx*1.5,e.y+dy*1.5,26,amber,'center');
    }
    vehicle(p.x,p.y,28,36,p.angle+Math.PI/2);
  }else if(id==='base_2d_platform'){
    // Same orthographic bounds as Summit's 512-unit vertical camera.
    // The visible left edge follows the runner with 220 units behind it.
    const scale=h*(s.zoom??1)/512, span=w/scale;
    const scroll=Math.min(Math.max(0,s.world_width-span),Math.max(0,p.x-220));
    for(const [depth,tint] of [[1,'#294262'],[2,'#233854'],[3,'#1b304e']]){
      c.beginPath();c.moveTo(0,h);
      for(let x=0;x<=w+60;x+=60){
        const u=x+scroll*depth*.10;
        c.lineTo(x,200+depth*60+Math.sin(u/75)*29+Math.sin(u/161+depth)*46);
      }
      c.lineTo(w,h);c.closePath();c.fillStyle=tint;c.fill();
    }
    c.translate(0,h/2); c.scale(scale,scale); c.translate(-scroll,-h/2);
    for(const e of s.entities){
      if(e.collected||e.x<scroll-e.width||e.x>scroll+span)continue;
      const {x,y,width:a,height:b}=e;
      switch(e.type){
        case 'platform':
          rect(x,y,a,b,'#274b63',2);
          if(e.solid){
            c.save(); c.beginPath(); c.rect(x,y,a,b); c.clip();
            for(let row=y+12;row<Math.min(h,y+b);row+=34){
              const offset=(row-y-12)%68 ? -24 : 0;
              for(let col=x+offset;col<x+a;col+=48){
                rect(col,row,46,32,'#365b73',4);
                line(col+6,row+3,col+36,row+3,'#436980',2);
              }
            }
            c.restore();
          }
          rect(x,y,a,9,e.solid?'#5ba494':'#7b9eb9',2);
          rect(x,y,a,3,e.solid?'#88d8ac':'#c4e4f5',1);
          break;
        case 'coin': coin(x,y,e.r);break;
        case 'spike':
          c.beginPath();c.moveTo(x,y+b);
          for(let i=0;i<3;i++){c.lineTo(x+a*(i+.5)/3,y);c.lineTo(x+a*(i+1)/3,y+b)}
          c.fillStyle=red;c.fill();break;
        case 'flag':rect(x,y,4,b,'white');rect(x,y,22,17,mint);break;
      }
    }
    rect(p.x-13,p.y-17,26,34,s.recovery?red:mint,8);
    rect(p.x+(p.vx<0?-13:-4),p.y-11,17,9,'#183552',3);
  }else{
    for(const [l,t,r,b] of s.regions)rect(l-3,t-3,r-l+6,b-t+6,'#6485a5',4);
    for(const [l,t,r,b] of s.regions)rect(l,t,r-l,b-t,'#385373');
    c.save();c.beginPath();for(const [l,t,r,b] of s.regions)c.rect(l,t,r-l,b-t);
    c.clip();
    for(let x=0;x<w;x+=40)line(x,0,x,h,'#a2c1dc20');
    for(let y=0;y<h;y+=40)line(0,y,w,y,'#a2c1dc20');
    c.restore();
    for(const e of s.entities){
      const {x,y,width:a,height:b}=e;
      if(e.type==='coin')coin(x+20,y+20,20);
      if(e.type==='obstacle'){
        rect(x,y,a,b,s.cursor?'#18283f':red,4);rect(x,y,a,Math.min(4,b),'#6786a8',2);
      }
      if(e.type==='enemy'){
        circle(x,y,e.r,red);circle(x,y,9,'#6e263c');
        line(x,y,x+e.vx*.36,y+e.vy*.36,'#fff0ce',4);
      }
    }
    if(s.cursor){
      const [x,y]=s.cursor;
      line(p.x,p.y,x,y,'#72f6c769',2);
      circle(p.x,p.y,p.r,mint);circle(p.x,p.y,8,'#19415e');
      line(x-13,y,x+13,y,mint,3);line(x,y-13,x,y+13,mint,3);
    }else{
      rect(p.x,p.y,80,80,mint,13);rect(p.x+12,p.y+12,56,56,'#146259',8);
      label('P',p.x+40,p.y+42,30,'white','center');
    }
  }
  c.restore();
}
