// Usage (from the repository root): node docs/build_final.js OUT.docx
const fs=require('fs');const path=require('path');const d=require('docx');
const {Document,Packer,Paragraph,TextRun,Table,TableRow,TableCell,WidthType,AlignmentType,HeadingLevel,BorderStyle,LevelFormat,ImageRun,Footer,PageNumber}=d;
const C=require('./final_content.js');
const F="Calibri";
const P=(t)=>new Paragraph({spacing:{after:110,line:259},alignment:AlignmentType.JUSTIFIED,children:[new TextRun({text:t,font:F,size:21})]});
const Rf=(t)=>new Paragraph({spacing:{after:60,line:245},indent:{left:360,hanging:360},children:[new TextRun({text:t,font:F,size:19})]});
const H=(t)=>new Paragraph({heading:HeadingLevel.HEADING_1,keepNext:true,spacing:{before:220,after:100},children:[new TextRun({text:t,font:F,size:25,bold:true})]});
const B=(t)=>new Paragraph({numbering:{reference:"bul",level:0},spacing:{after:70,line:259},alignment:AlignmentType.JUSTIFIED,children:[new TextRun({text:t,font:F,size:21})]});
const bord={style:BorderStyle.SINGLE,size:4,color:"000000"};
const cell=(t,w,hdr)=>new TableCell({width:{size:w,type:WidthType.DXA},borders:{top:bord,bottom:bord,left:bord,right:bord},margins:{top:50,bottom:50,left:90,right:90},children:[new Paragraph({spacing:{after:0},children:[new TextRun({text:t,font:F,size:18,bold:!!hdr})]})]});
const T=(widths,rows)=>new Table({alignment:AlignmentType.CENTER,columnWidths:widths,width:{size:widths.reduce((a,b)=>a+b,0),type:WidthType.DXA},rows:rows.map((r,i)=>new TableRow({cantSplit:true,children:r.map((c,j)=>cell(c,widths[j],i===0||(j===0&&/Arif|Sridhar|Abueida/.test(c))))}))});
const gap=()=>new Paragraph({spacing:{after:90},children:[]});
const center=(t,size,bold,after)=>new Paragraph({alignment:AlignmentType.CENTER,spacing:{after},children:[new TextRun({text:t,font:F,size,bold})]});
function pngSize(file){const b=fs.readFileSync(file);return {w:b.readUInt32BE(16),h:b.readUInt32BE(20)};}
function Fig(file,inches,caption){const s=pngSize(file);const w=Math.round(inches*96);const h=Math.round(w*s.h/s.w);
 return [new Paragraph({alignment:AlignmentType.CENTER,keepNext:true,spacing:{before:60,after:40},children:[new ImageRun({type:"png",data:fs.readFileSync(file),transformation:{width:w,height:h}})]}),
         new Paragraph({alignment:AlignmentType.CENTER,spacing:{after:130},children:[new TextRun({text:caption,font:F,size:19,italics:true})]})];}
const kids=[center(C.title,30,true,60),...C.sub.map((s,i)=>center(s,21,false,i===C.sub.length-1?220:40))];
for(const b of C.blocks){
 if(b[0]==="h")kids.push(H(b[1]));else if(b[0]==="p")kids.push(P(b[1]));else if(b[0]==="b")kids.push(B(b[1]));else if(b[0]==="r")kids.push(Rf(b[1]));
 else if(b[0]==="t"){kids.push(T(b[1],b[2]));kids.push(gap());}
 else if(b[0]==="f")kids.push(...Fig(b[1],b[2],b[3]));
}
const doc=new Document({
 numbering:{config:[{reference:"bul",levels:[{level:0,format:LevelFormat.BULLET,text:"•",alignment:AlignmentType.LEFT,style:{paragraph:{indent:{left:540,hanging:270}}}}]}]},
 styles:{default:{document:{run:{font:F,size:21,color:"000000"}}},paragraphStyles:[{id:"Heading1",name:"Heading 1",basedOn:"Normal",next:"Normal",quickFormat:true,run:{font:F,size:25,bold:true,color:"000000"},paragraph:{spacing:{before:220,after:100}}}]},
 sections:[{properties:{page:{size:{width:12240,height:15840},margin:{top:1080,bottom:1080,left:1150,right:1150}}},
  footers:{default:new Footer({children:[new Paragraph({alignment:AlignmentType.CENTER,children:[new TextRun({children:[PageNumber.CURRENT],font:F,size:18})]})]})},children:kids}]});
Packer.toBuffer(doc).then(b=>{const out=process.argv[2];fs.writeFileSync(out,b);console.log("wrote",out,b.length);});
