const fs=require('fs'),sharp=require('sharp');
async function model(name){
 const dir='libero/libero/assets/stable_hope_objects/'+name;
 let buf=fs.readFileSync(dir+'/visual/'+name+'_vis.msh'), b=buf.byteOffset, m=buf.buffer;
 let [v,n,t,f]=new Int32Array(m,b,4);
 let p=new Float32Array(m,b+16,3*v), uv=new Float32Array(m,b+16+12*(v+n),t*2), faces=new Int32Array(m,b+16+12*(v+n)+8*t,3*f);
 const data=await sharp(dir+'/texture_map.png').removeAlpha().raw().toBuffer();
 function render(view,scale){
 let pts=[], w=0,h=0;
 for(let k=0;k<v;k++){
  let point=view(p[3*k],p[3*k+1],p[3*k+2]);
  let [x,y,z]=point; x*=scale;y*=scale;
  w=Math.max(w,Math.abs(x));h=Math.max(h,Math.abs(y));
  pts.push([x,y,z,uv[2*k]*2048,uv[2*k+1]*2048]);
 }
 w=Math.ceil(w)*2+12;h=Math.ceil(h)*2+12;
 for(let p of pts){p[0]+=w/2;p[1]+=h/2}
 let png=Buffer.alloc(w*h*4),depth=new Float32Array(w*h).fill(-1000)
 for(let j=0;j<faces.length;j+=3){
  let a=pts[faces[j]], b=pts[faces[j+1]], c=pts[faces[j+2]];
  let ux=b[0]-a[0],uy=b[1]-a[1],vx=c[0]-a[0],vy=c[1]-a[1],det=ux*vy-vx*uy;
  if(det==0)continue;
  let x1=Math.ceil(Math.min(a[0],b[0],c[0])),x2=Math.floor(Math.max(a[0],b[0],c[0])),y1=Math.ceil(Math.min(a[1],b[1],c[1])),y2=Math.floor(Math.max(a[1],b[1],c[1]));
  for(let y=y1;y<=y2;y++)for(let x=x1;x<=x2;x++){
   let u=((x-a[0])*vy-(y-a[1])*vx)/det, v=(-(x-a[0])*uy+(y-a[1])*ux)/det, r=1-u-v;
   if(u<0||v<0||r<0)continue;
   let z=a[2]*r+b[2]*u+c[2]*v,i=y*w+x;
   if(z<=depth[i])continue;
   depth[i]=z;
   let tx=Math.floor(a[3]*r+b[3]*u+c[3]*v),ty=Math.floor(a[4]*r+b[4]*u+c[4]*v);
   let l=(ty*2048+tx)*3;
   png[i*4]=data[l];png[i*4+1]=data[l+1];png[i*4+2]=data[l+2];png[i*4+3]=255;
  }
 }
 return sharp(png,{raw:{width:w,height:h,channels:4}}).png();
 }
 const views=[(x,y,z)=>[x,-y,z],(x,y,z)=>[x,y,-z],(x,y,z)=>[x,-z,-y],(x,y,z)=>[-x,-z,y],(x,y,z)=>[y,-z,x],(x,y,z)=>[-y,-z,-x]];
 await render(views[0],170).toFile(__dirname+"/"+name+"-top.png"); const images=[];
 for(let i=0;i<views.length;i++){
  const v=render(views[i],104);
  images.push({input:await v.toBuffer(),left:[0,0,0,0,0,587][i],top:[0,570,1140,1410,1680,1680][i]});
 }
 await sharp({create:{width:1160,height:1950,channels:3,background:'#eee'}}).composite(images).png().toFile(__dirname+'/'+name+'-refs.png')
}
Promise.all(['butter','cream_cheese'].map(model))



