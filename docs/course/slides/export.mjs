// The editable master is main.tex. This is its portable slide-show export.
import fs from 'node:fs/promises';
import path from 'node:path';
import {fileURLToPath} from 'node:url';
import {execFileSync} from 'node:child_process';
import {Presentation,PresentationFile} from '@oai/artifact-tool';
const base=path.dirname(fileURLToPath(import.meta.url));
process.chdir(base);
const tmp=await fs.mkdtemp(path.resolve('.beamer-'));
const text=(await fs.readFile('speaker-notes.md','utf8')).replace(/\r\n?/g,'\n');
const slides=text.split('\n## 答疑')[0].split(/\n## (?=\d\d )/).slice(1);
const deck=Presentation.create({slideSize:{width:1280,height:720}});
let time=0;
const prepare=String.raw`
import sys,fitz,os
orig=fitz.open("Out-of-the-Mask.pdf")
blob=orig.tobytes(garbage=4,deflate=True)
pdf=fitz.open(stream=blob,filetype="pdf")
assert len(pdf)==len(orig)==int(sys.argv[2])
for i,p in enumerate(pdf):
    assert orig[i].get_text()==p.get_text() and orig[i].get_pixmap().digest==p.get_pixmap().digest
    r=p.rect
    assert abs(r.width/r.height-16/9)<.001
    a=p.get_pixmap(matrix=fitz.Matrix(1919.95/r.width,1079.95/r.height),alpha=False)
    assert a.width==1920 and a.height==1080
    a.save(os.path.join(sys.argv[1],str(i)+'.png'))
orig.close()
with open('Out-of-the-Mask.pdf','wb') as out: out.write(blob)
`;
execFileSync(process.env.PYTHON || 'python',['-c',prepare,tmp,String(slides.length)],{stdio:'inherit'});
for(const [i,entry] of slides.entries()){
 const [head,...body]=entry.trim().split(/\n+/);
 const [idx,m,s,M,S]=head.match(/\d+/g).map(Number);
 if(idx!==i+1 || time!==60*m+s)throw Error(head);
 time=M*60+S;
 const src=body.pop();
 if(!src.startsWith('来源：'))throw Error('Missing citation '+head);
 const slide=deck.slides.add();
 slide.images.add({blob:await fs.readFile(path.join(tmp,i+'.png')),contentType:'image/png',alt:head,fit:'contain',position:{left:0,top:0,width:1280,height:720}});
 const h=(run)=>({runs:[{run,textStyle:{bold:true}}]});
 const bullet=run=>({runs:[{run}],bulletCharacter:'•',marginLeft:180000,indent:-150000});
 slide.speakerNotes.text=[h('Notes'),...[head,...body].map(bullet),{runs:[]},{runs:[]},h('Sources'),bullet(src.slice(3))];
}
if(time!==600)throw Error('Expected 10 minutes');
const output=path.resolve('Out-of-the-Mask.pptx');
await(await PresentationFile.exportPptx(deck)).save(output);
console.log(output,slides.length);
for(let i=0;i<slides.length;i++)await fs.unlink(path.join(tmp,i+'.png'));
await fs.rmdir(tmp);
