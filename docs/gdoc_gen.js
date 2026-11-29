// Generate Google Docs batchUpdate requests from a content module.
// node gdoc_gen.js CONTENT.js DOC_END_INDEX  -> writes gdoc_req1.json (text+styles), gdoc_req2.json (table inserts), gdoc_tables.json
const fs=require('fs');const C=require(require('path').resolve(process.argv[2]));const END=parseInt(process.argv[3]);
let text="",idx=1,reqs=[],bullets=[],bolds=[],tables=[];
const add=(t)=>{const s=idx;text+=t+"\n";idx+=t.length+1;return [s,idx-1];};
let r=add(C.title);bolds.push([...r,14]);
for(const s of C.sub){add(s);}
let ti=0;
for(const b of C.blocks){
 if(b[0]==="h"){r=add(b[1]);bolds.push([...r,13]);}
 else if(b[0]==="p")add(b[1]);
 else if(b[0]==="b"){r=add(b[1]);bullets.push(r);}
 else if(b[0]==="t"){r=add("[[TABLE"+ti+"]]");tables.push({rows:b[2],s:r[0],e:r[1]});ti++;}
}
if(END>1)reqs.push({deleteContentRange:{range:{startIndex:1,endIndex:END}}});
reqs.push({insertText:{location:{index:1},text}});
reqs.push({updateParagraphStyle:{range:{startIndex:1,endIndex:idx},paragraphStyle:{namedStyleType:"NORMAL_TEXT",alignment:"START",spaceBelow:{magnitude:6,unit:"PT"}},fields:"namedStyleType,alignment,spaceBelow"}});
reqs.push({updateTextStyle:{range:{startIndex:1,endIndex:idx},textStyle:{bold:false,fontSize:{magnitude:10,unit:"PT"},weightedFontFamily:{fontFamily:"Calibri",weight:400},foregroundColor:{color:{rgbColor:{red:0,green:0,blue:0}}}},fields:"bold,fontSize,weightedFontFamily,foregroundColor"}});
const titleEnd=[C.title,...C.sub].reduce((a,t)=>a+t.length+1,1);
reqs.push({updateParagraphStyle:{range:{startIndex:1,endIndex:titleEnd},paragraphStyle:{alignment:"CENTER"},fields:"alignment"}});
for(const [s,e,size] of bolds)reqs.push({updateTextStyle:{range:{startIndex:s,endIndex:e},textStyle:{bold:true,fontSize:{magnitude:size,unit:"PT"}},fields:"bold,fontSize"}});
let groups=[];for(const [s,e] of bullets){const g=groups[groups.length-1];if(g&&g[1]+1===s)g[1]=e;else groups.push([s,e]);}
for(const [s,e] of groups)reqs.push({createParagraphBullets:{range:{startIndex:s,endIndex:e},bulletPreset:"BULLET_DISC_CIRCLE_SQUARE"}});
let t2=[];for(let i=tables.length-1;i>=0;i--){const t=tables[i];t2.push({deleteContentRange:{range:{startIndex:t.s,endIndex:t.e}}});t2.push({insertTable:{rows:t.rows.length,columns:t.rows[0].length,location:{index:t.s}}});}
fs.writeFileSync('gdoc_req1.json',JSON.stringify(reqs));fs.writeFileSync('gdoc_req2.json',JSON.stringify(t2));
fs.writeFileSync('gdoc_tables.json',JSON.stringify(tables.map(t=>({rows:t.rows,widths:null}))));
console.log("text chars",idx-1,"tables",tables.length);
