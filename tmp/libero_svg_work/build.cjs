const fs=require('fs'),sharp=require('sharp'),path=require('path')
const cheese=require('./cheese.cjs'),butter=require('./butter.cjs')
const dest=path.resolve(__dirname,'../../output/libero_svg')
const n=x=>Math.round(x*100000)/100000
const color=(id)=>'url(#'+id+')'
const grad=(id,stops,dir='0 0 0 1')=>{
 const [x1,y1,x2,y2]=dir.split(' ')
 return '<linearGradient id="'+id+'" x1="'+x1+'" y1="'+y1+'" x2="'+x2+'" y2="'+y2+'">'+stops.map(([pct,hex,op=1])=>'<stop offset="'+pct+'" stop-color="#'+hex+'" stop-opacity="'+op+'"/>').join('')+'</linearGradient>'
}
const rect=(x,y,w,h,f,extra='')=>`<rect x="${x}" y="${y}" width="${w}" height="${h}" fill="${f}" ${extra}/>`
const g=(tr,content,id='')=>'<g'+(id?' id="'+id+'"':'')+' transform="'+tr+'">'+content+'</g>\n'
const rep=(x,y,kx,ky,d,id='')=>g('translate('+x+' '+y+') scale('+kx+' '+ky+')',d,id)
const line=(d,c,w,opacity)=>`<path d="${d}" fill="none" stroke="${c}" stroke-width="${w}" opacity="${opacity}" stroke-linecap="round" stroke-linejoin="round"/>`
function compose(type,flat,azimuth=18,elevation=49){
 const cc=type==='cream_cheese', art=cc?cheese:butter, name=cc?'Cream Cheese':'Butter'
 const w=1060,h=cc?557:550,d=cc?233:242,sideClr=cc?'#acb8c4':'#c83411',ink=cc?'#384457':'#6b1a0b'
 const a=azimuth*Math.PI/180,b=elevation*Math.PI/180
 const xx=n(Math.cos(a)),xy=-n(Math.sin(a)*Math.sin(b)),yx=n(Math.sin(a)),yy=n(Math.cos(a)*Math.sin(b)),zy=n(Math.cos(b))
 const W=flat?w:w*xx+h*yx, H=flat?h:h*yy-w*xy+d*zy
 const pad=flat?0:Math.ceil(.026*W),width=Math.ceil(W+2*pad),height=Math.ceil(H+2*pad),pixels=flat?3180:3600
 const A=n(w*xx),B=n(w*xy),C=n(h*yx),D=n(h*yy),E=n(d*zy)
 const defs=art.defs+grad('long-panel',cc?[[0,'969fad'],[.04,'c8d0d8'],[.32,'bbc5d1'],[.68,'a4b1c0'],[.93,'b7c1cc'],[1,'8794a3']]:[[0,'ae310e'],[.058,'e74d18'],[.18,'d43612'],[.56,'c02c0c'],[.94,'d83d11'],[1,'992609']])+
 grad('end-panel',cc?[[0,'606979'],[.036,'a2afb9'],[.35,'9eacb9'],[.86,'8e9dad'],[1,'6e7d8f']]:[[0,'741c0c'],[.055,'b32d11'],[.36,'b62409'],[.95,'a41c09'],[1,'75200b']])+
 grad('end-shadow',cc?[[0,'142337',.22],[.05,'354766',0],[.48,'22395e',.07],[.96,'132347',.15],[1,'203658',.28]]:[[0,'681b07',.32],[.11,'701208',.1],[.65,'6b0e07',.16],[.93,'590903',.19],[1,'4f0c07',.35]],'0 0 1 0')+
 grad('front-shadow',cc?[[0,'253852',.29],[.018,'12263b',.18],[.21,'112141',.085],[.53,'273e6b',.13],[.92,'24395d',.05],[1,'192b46',.17]]:[[0,'6f1201',.38],[.07,'641202',.23],[.5,'520600',.12],[.98,'6e1406',.09],[1,'651009',.29]],'0 0 1 0')+
 grad('left-roll',[[0,'1b1d2a',.25],[.12,'fffaf0',.35],[.32,'ffffff',.18],[1,'fffdf7',0]],'0 0 1 0')+
 grad('top-roll',[[0,'4a3432',.17],[.17,'ffffff',.44],[.29,'fff8ef',.18],[1,'fffdfa',0]])+
 grad('bottom-roll',[[0,'fffdfa',0],[.69,'fffaf2',.14],[.92,'fffdf8',.5],[1,'fffaf0',.84]])+
 grad('varnish',[[0,'ffffff',.1],[.2,'ffffff',.01],[.49,'ffffff',0],[.9,'fff6e8',.05],[1,'ffffff',.12]],'0 .1 1 .85')+
 '<clipPath id="top-cut"><rect width="'+w+'" height="'+h+'" rx="7"/></clipPath>'
 let topArt=g('scale(1 '+n(h/(cc?540:530))+') translate(-20 '+(cc?-14:-19)+')', art.top,'label')
 let top=`<g clip-path="url(#top-cut)">${topArt}
 ${rect(0,0,w,h,color('varnish'))}
 ${rect(0,0,w,16,color('top-roll'))}
 ${rect(0,0,14,h,color('left-roll'))}
 ${rect(0,h-17,w,17,color('bottom-roll'))}
 ${g('translate('+w+' 0) scale(-1 1)',rect(0,0,10,h,color('left-roll')))}
 ${line('M3 5H1055', '#ffffff',1.5,.35)}
 ${line('M3 8V'+(h-5),'#fcffff',1.5,.38)}
 ${line('M8 '+(h-2)+'H1051','#ffffff',1.25,.62)}
 </g>`
 let front=rect(0,0,w,d,color('long-panel'),'rx="5"')
 front+=cc?rep(281,-19,.45,.456,cheese.badge,'front-mark'):rep(33,29,.549,.57,butter.freshpair,'front-farm')+rep(312,28,1.099,1.085,butter.name,'front-butter')
 front+=rect(0,0,w,d,color('front-shadow'),'rx="5"')
 front+=line('M6 5H1053',ink,1.8,.32)+line('M7 8H1053','#fff',1.2,.28)
 front+=line('M4 '+(d-7)+'H1055',ink,2,.32)+line('M5 '+(d-5)+'H1054','#ffe7ce',2,.2)
 front+=line('M4 8V'+(d-8),'#fff3df',2,.2)+line('M1056 8V'+(d-9),ink,2,.32)
 let end=rect(0,0,h,d,color('end-panel'),'rx="5"')
 end+='<path d="M3 8L'+(h-3)+' 8V'+(d-7)+'L3 '+(d-7)+'Z" fill="'+ink+'" opacity=".46"/>'
 end+='<path d="M5 11L'+(h-6)+' 11L'+(h-10)+' '+(d-15)+'Q'+(h-11)+' '+(d-9)+' '+(h-18)+' '+(d-9)+'H17Q9 '+(d-9)+' 9 '+(d-16)+'Z" fill="url(#end-panel)"/>'
 end+=cc?rep(31,-13,.448,.443,cheese.badge,'end-mark'):rep(44,22,.478,.462,butter.farm+g('translate(497 2)',butter.fresh),'end-farm')+rep(44,102,.712,.7,butter.name,'end-butter')
 if(!cc) end=end.replace('id="end-farm"','id="end-farm" fill="url(#gold)"')
 end+=rect(0,0,h,d,color('end-shadow'),'rx="5"')
 end+=line('M6 11L'+(h-7)+' 11','#fff',2,.35)+line('M6 11L11 '+(d-14)+'H'+(h-12),'#fafffe',2,.2)
 end+=line('M8 '+(d-8)+'H'+(h-10),ink,4,.68)
 end+=line('M3 5L10 12M'+(h-3)+' 5l-6 7M'+(h-2)+' '+(d-4)+'l-10 -10M3 '+(d-4)+'l10 -10',ink,2,.71)
 const shape='M0 6Q0 1 6 -1.5L'+(A-6)+' '+(B+1.5)+'Q'+A+' '+B+' '+(A+3)+' '+(B+5)+'L'+(A+C-2)+' '+(B+D-6)+'Q'+(A+C)+' '+(B+D-1)+' '+(A+C)+' '+(B+D+6)+'V'+(B+D+E-6)+'Q'+(A+C)+' '+(B+D+E)+' '+(A+C-5)+' '+(B+D+E+1.25)+'L'+(C+6)+' '+(D+E-1.5)+'Q'+C+' '+(D+E)+' '+(C-3)+' '+(D+E-5)+'L3 '+(E+6)+'Q0 '+(E+1)+' 0 '+(E-5)+'Z'
 const base='<path d="'+shape+'" fill="'+sideClr+'" stroke="'+ink+'" stroke-width="1.45" stroke-opacity=".45"/>'
 let main=flat?top:g('translate('+pad+' '+n(pad-B)+')',base+
 g('matrix('+[yx,yy,0,zy,0,0].join(' ')+')',end,'left-end')+
 g('matrix('+[xx,xy,0,zy,C,D].join(' ')+')',front,'front')+
 g('matrix('+[xx,xy,yx,yy,0,0].join(' ')+')',top,'top')+
 line('M'+(C-.2)+' '+(D+2)+'v'+(E-5),ink,1.2,.45),'box')
 const title='LIBERO · '+name+(flat?' · Face':'')
 const desc='Vector redrawing of the '+name+' package in LIBERO, based on stable_hope_objects/'+type+' (model and UV texture). '+(cc?'Cream Cheese. Fresh Taste. NET WT 8 OZ (226 g).':'Farm Fresh Butter. Unsalted. 2 Sticks.')
 const out=`<?xml version="1.0" encoding="UTF-8"?>
<svg xmlns="http://www.w3.org/2000/svg" width="${pixels}" height="${Math.round(pixels*height/width)}" viewBox="0 0 ${width} ${height}" role="img" aria-labelledby="title desc">
<title id="title">${title}</title>
<desc id="desc">${desc}</desc>
<defs>
${defs}
</defs>
${main}
</svg>\n`
 const prefix=(cc?'cream-':'butter-')+(flat?'face-':'box-')
 return out.replace(/<(linearGradient|radialGradient) id="([^"]+)"[^>]*>.*?<\/\1>/gs,(all,kind,id)=>out.includes('url(#'+id+')')?all:'')
  .replace(/id="([^"]+)"/g,(_,id)=>'id="'+prefix+id+'"').replaceAll('url(#','url(#'+prefix)
  .replace('aria-labelledby="title desc"','aria-labelledby="'+prefix+'title '+prefix+'desc"')
  .replace(/([0-9]+)\.(\d{5})\d{6,}/g,'$1.$2')
}
async function run(){
 for(let name of ['cream_cheese','butter'])for(let flat of [false,true]){
   let svg=compose(name,flat),key=name+(flat?'_face':'')
   fs.writeFileSync(path.join(dest,key+'.svg'),svg,'utf8')
   await sharp(Buffer.from(svg)).resize(1110).png().toFile(path.join(__dirname,key+'.png'))
 }
}
run()


