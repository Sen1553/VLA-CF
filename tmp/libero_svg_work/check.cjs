const fs=require('fs'),sharp=require('sharp'),path=require('path'),assert=require('assert')
const dest=path.resolve(__dirname,'../../output/libero_svg')
async function verify(){
  const layers=[]
  const seen=new Set()
  for(const key of ['cream_cheese','butter','cream_cheese_face','butter_face']){
    const f=path.join(dest,key+'.svg'), s=fs.readFileSync(f,'utf8')
    const ids=[...s.matchAll(/\bid="([^"]+)"/g)].map(a=>a[1])
    for(const id of ids){assert(!seen.has(id));seen.add(id)}
    for(const m of s.matchAll(/url\(#([^)]+)\)/g)) assert(ids.includes(m[1]))
    assert(!/(<image|<text|<script|foreignObject|href=|data:|NaN|undefined|Infinity)/i.test(s))
    const {data,info}=await sharp(f,{density:105}).ensureAlpha().raw().toBuffer({resolveWithObject:true})
    const {width:w,height:h}=info
    const alpha=(x,y)=>data[4*(x+y*w)+3]
    assert(alpha(Math.floor(w/2),Math.floor(h/2))===255)
    assert(alpha(0,0)===0&&alpha(w-1,0)===0&&alpha(w-1,h-1)===0&&alpha(0,h-1)===0)
    if(!key.endsWith('_face')){
     const res=await sharp(f).resize(850).png().toBuffer({resolveWithObject:true})
     layers.push({input:res.data,top:Math.round((600-res.info.height)/2),left:key==='butter'?866:0})
    }
    console.log(key,w,h,(s.match(/<path /g)||[]).length,'paths, checks passed')
  }
  await sharp({create:{width:1716,height:600,channels:4,background:'#ffffff00'}}).composite(layers).png().toFile(path.join(dest,'preview.png'))
}
verify()
