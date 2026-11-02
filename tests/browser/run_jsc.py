#!/usr/bin/env python3
"""Optional Linux smoke test using JavaScriptCore with a mock DOM and virtual timers.

Runs the same assertions as tests/browser/adapter.html, without launching a browser.
This does not test actual DOM rendering, extension injection, or the live service.
Requires libjavascriptcoregtk-4.1.so.0, with no Python packages.
"""
import ctypes as c, os, pathlib, re, json, sys
os.environ['JSC_useJIT']='false'
lib=c.CDLL('/usr/lib/x86_64-linux-gnu/libjavascriptcoregtk-4.1.so.0')
ptr=c.c_void_p
lib.JSGlobalContextCreate.argtypes=[ptr];lib.JSGlobalContextCreate.restype=ptr
lib.JSStringCreateWithUTF8CString.argtypes=[c.c_char_p];lib.JSStringCreateWithUTF8CString.restype=ptr
lib.JSEvaluateScript.argtypes=[ptr,ptr,ptr,ptr,c.c_int,c.POINTER(ptr)];lib.JSEvaluateScript.restype=ptr
lib.JSValueToStringCopy.argtypes=[ptr,ptr,c.POINTER(ptr)];lib.JSValueToStringCopy.restype=ptr
lib.JSStringGetMaximumUTF8CStringSize.argtypes=[ptr];lib.JSStringGetMaximumUTF8CStringSize.restype=c.c_size_t
lib.JSStringGetUTF8CString.argtypes=[ptr,c.c_char_p,c.c_size_t];lib.JSStringGetUTF8CString.restype=c.c_size_t
lib.JSStringRelease.argtypes=[ptr]
ctx=lib.JSGlobalContextCreate(None)
def string(p):
 n=lib.JSStringGetMaximumUTF8CStringSize(p);b=c.create_string_buffer(n);lib.JSStringGetUTF8CString(p,b,n);lib.JSStringRelease(p);return b.value.decode()
def run(code):
 s=lib.JSStringCreateWithUTF8CString(code.encode());ex=ptr();v=lib.JSEvaluateScript(ctx,s,None,None,1,c.byref(ex));lib.JSStringRelease(s)
 if ex: raise RuntimeError(string(lib.JSValueToStringCopy(ctx,ex,None)))
 return string(lib.JSValueToStringCopy(ctx,v,None))
root=pathlib.Path(__file__).resolve().parents[2];adapter=(root/'browser/adapter.js').read_text()
run('globalThis.__adapter='+json.dumps(adapter))
run('''
globalThis.location={origin:'https://www.figgie.com'};
const eventListeners=new Map();
globalThis.window=globalThis;
globalThis.addEventListener=(n,f)=>{if(!eventListeners.has(n))eventListeners.set(n,new Set());eventListeners.get(n).add(f);};
globalThis.removeEventListener=(n,f)=>eventListeners.get(n)?.delete(f);
globalThis.postMessage=(data)=>setTimeout(()=>{for(const f of eventListeners.get('message')||[])f({data,source:globalThis,origin:location.origin});},0);
let now=0, nextTimer=0; const tasks=new Map();
globalThis.performance={now:()=>now};
globalThis.console={info(){},debug(){},error(){}};
globalThis.setTimeout=(fn,delay=0)=>{const id=++nextTimer;tasks.set(id,{fn,time:now+delay});return id};
globalThis.setInterval=(fn,delay)=>{const id=++nextTimer;tasks.set(id,{fn,time:now+delay,delay});return id};
globalThis.clearInterval=id=>tasks.delete(id);
globalThis.clearTimeout=id=>tasks.delete(id);
globalThis.queueMicrotask=fn=>Promise.resolve().then(fn);
globalThis.__step=()=>{const item=[...tasks].sort((a,b)=>a[1].time-b[1].time)[0];if(!item)return;const [id,t]=item;tasks.delete(id);now=t.time;if(t.delay)tasks.set(id,{...t,time:now+t.delay});t.fn();};
const hosts=[];
class Element {
 constructor(tag){this.tag=tag;this.textContent='';}
 attachShadow(){return this.shadowRoot=new Shadow();}
 remove(){const i=hosts.indexOf(this);if(i>=0)hosts.splice(i,1);}
}
class Shadow {
 constructor(){this.nodes=new Map();this.innerHTML='';}
 getElementById(id){if(!this.nodes.has(id))this.nodes.set(id,new Element(id));return this.nodes.get(id);}
 querySelector(id){return this.getElementById(id);}
 get textContent(){return this.innerHTML+[...this.nodes.values()].map(n=>n.textContent).join('');}
}
const result=new Element('pre');
const append=e=>{if(e.tag==='script'){eval(__adapter);e.onload();}else hosts.push(e);};
globalThis.document={createElement:tag=>new Element(tag),documentElement:{append},body:{append},getElementById:()=>result,querySelector:()=>hosts[0],querySelectorAll:()=>hosts};
''')
harness=root/(sys.argv[1] if len(sys.argv)>1 else 'tests/browser/adapter.html')
for attrs, body in re.findall(r'<script([^>]*)>(.*?)</script>', harness.read_text(), re.S):
 source=re.search(r'src="([^"]+)"',attrs)
 run((harness.parent/source.group(1)).read_text() if source else body)
for _ in range(500):
 output=run('result.textContent')
 if 'ALL PASSED' in output or 'FAIL ' in output:break
 run('__step()')
print(output)
if 'ALL PASSED' not in output:raise SystemExit(1)
