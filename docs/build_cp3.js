// Usage: node build_cp3.js OUT.docx   (reads cp3_content.js after fill_bart.js has replaced placeholders)
const fs=require('fs');const d=require('docx');
const {Document,Packer,Paragraph,TextRun,Table,TableRow,TableCell,WidthType,AlignmentType,HeadingLevel,BorderStyle,LevelFormat}=d;
const C=require('./cp3_content.js');
const F="Calibri";
const P=(t)=>new Paragraph({spacing:{after:90,line:247},children:[new TextRun({text:t,font:F,size:20})]});
const H=(t)=>new Paragraph({heading:HeadingLevel.HEADING_1,spacing:{before:240,after:100},children:[new TextRun({text:t,font:F,size:26,bold:true})]});
const B=(t)=>new Paragraph({numbering:{reference:"bul",level:0},spacing:{after:60,line:264},children:[new TextRun({text:t,font:F,size:20})]});
const bord={style:BorderStyle.SINGLE,size:4,color:"000000"};
const cell=(t,w,hdr)=>new TableCell({width:{size:w,type:WidthType.DXA},borders:{top:bord,bottom:bord,left:bord,right:bord},margins:{top:60,bottom:60,left:100,right:100},children:[new Paragraph({spacing:{after:0},children:[new TextRun({text:t,font:F,size:19,bold:!!hdr})]})]});
const T=(widths,rows)=>new Table({columnWidths:widths,width:{size:widths.reduce((a,b)=>a+b,0),type:WidthType.DXA},rows:rows.map((r,i)=>new TableRow({children:r.map((c,j)=>cell(c,widths[j],i===0))}))});
const gap=()=>new Paragraph({spacing:{after:80},children:[]});
const center=(t,size,bold,after)=>new Paragraph({alignment:AlignmentType.CENTER,spacing:{after},children:[new TextRun({text:t,font:F,size,bold})]});
const kids=[center(C.title,28,true,40),center(C.sub[0],21,false,40),center(C.sub[1],21,false,40),center(C.sub[2],21,false,200)];
for(const b of C.blocks){
 if(b[0]==="h")kids.push(H(b[1]));else if(b[0]==="p")kids.push(P(b[1]));else if(b[0]==="b")kids.push(B(b[1]));
 else if(b[0]==="t"){kids.push(T(b[1],b[2]));kids.push(gap());}
}
const left=JSON.stringify(C).match(/__[A-Z0-9_]+__/g);if(left){console.error("unfilled placeholders:",left);process.exit(1);}
const doc=new Document({
 numbering:{config:[{reference:"bul",levels:[{level:0,format:LevelFormat.BULLET,text:"•",alignment:AlignmentType.LEFT,style:{paragraph:{indent:{left:540,hanging:270}}}}]}]},
 styles:{default:{document:{run:{font:F,size:20,color:"000000"}}},paragraphStyles:[{id:"Heading1",name:"Heading 1",basedOn:"Normal",next:"Normal",quickFormat:true,run:{font:F,size:26,bold:true,color:"000000"},paragraph:{spacing:{before:240,after:100}}}]},
 sections:[{properties:{page:{size:{width:12240,height:15840},margin:{top:850,bottom:850,left:1000,right:1000}}},children:kids}]});
Packer.toBuffer(doc).then(b=>{const out=process.argv[2];fs.writeFileSync(out,b);console.log("wrote",out,b.length);});
