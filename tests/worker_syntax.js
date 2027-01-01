// Build the worker source exactly as the page does, then syntax-check it.
const h=require('fs').readFileSync(process.argv[2] || __dirname + "/../beta.html",'utf8');
const engine=h.match(/<script id="engine" type="text\/plain">([\s\S]*?)<\/script>/)[1];
const i=h.indexOf('const workerSrc = document.getElementById("engine").textContent +');
const start=h.indexOf('`',i); let j=start+1; for(;j<h.length;j++){ if(h[j]==='\\'){j++;continue} if(h[j]==='`')break; }
const tail=eval(h.slice(start,j+1));
try{ new Function(engine+tail); console.log('worker syntax ok'); }catch(e){ console.log('WORKER SYNTAX ERROR:', e.message); process.exit(1); }
