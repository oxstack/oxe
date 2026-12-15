// Node 22+. Uses a disposable, loopback-only oxe serve instance.
import assert from 'node:assert/strict';
import { once } from 'node:events';

const root = 'http://127.0.0.1:' + Number(process.argv[2] || 18090);
const model = 'voice-test';
const input = 'Timer set. '.repeat(process.argv[3] === 'short' ? 1 : 8);
const deadline = setTimeout(() => { throw Error('loopback timed out'); }, 180000);

async function request(path, init) {
    const r = await fetch(root + path, init);
    if (!r.ok) throw Error(await r.text());
    return r;
}
const models = await (await request('/v1/models')).json();
const row = models.data.find(m => m.id === model);
assert(row.oxe_hints.synthetic && row.oxe_hints.realtime);
const props = await (await request('/props')).json();
assert(props.oxe_hints.audio_models.some(m => m.id === model));
assert.equal(props.oxe_hints.protocol_version, 1);
const local = await (await request("/_local/status")).json();
assert.equal(local.model_limits[model].capabilities.realtime, true);
assert(Array.isArray(local.hibernated_models));
async function synth(response_format) {
    const response = await request('/v1/audio/speech', {
        method: 'POST', headers: {'Content-Type':'application/json'},
        body: JSON.stringify({model, input, voice:'fixture', response_format})
    });
    return Buffer.from(await response.arrayBuffer());
}
const wav = await synth('wav');
const pcm = wav.subarray(44);
assert.equal(wav.readUInt32LE(40), pcm.length);
assert.deepEqual(await synth('pcm'), pcm);
const form = new FormData();
form.append('model',model);
form.append('file',new Blob([wav]),'loopback.wav');
const result = await request('/v1/audio/transcriptions',{method:'POST',body:form});
assert.equal((await result.json()).text,input);

const connect = performance.now();
const socket = new WebSocket(root.replace('http','ws')+'/v1/realtime?model='+model);
const send = (type, fields = {}) => socket.send(JSON.stringify({type,...fields}));
const messages = [];
let wake;
socket.onmessage = e => { messages.push(JSON.parse(e.data)); wake?.(); };
async function next(type) {
    if (!messages.length) await new Promise(resolve => {wake = resolve;});
    const event = messages.shift();
    if (type) assert.equal(event.type,type,JSON.stringify(event.error));
    return event;
}
await next('session.created');
const ready = performance.now() - connect;
send('session.update',{session:{turn_detection:null}});
await next('session.updated');
send('input_audio_buffer.append',{event_id:'invalid',audio:'bad!'});
assert.equal((await next('error')).error.event_id,'invalid');
send('input_audio_buffer.clear');
await next('input_audio_buffer.cleared');
for (let i=0;i<pcm.length;i+=4800)
    send('input_audio_buffer.append',{audio:pcm.subarray(i,i+4800).toString('base64')});
send('input_audio_buffer.commit');
const committed = await next('input_audio_buffer.committed');
const frames = 1 + Math.floor((Math.floor(pcm.length/3)-400)/160);
assert.deepEqual(committed.oxe,{mel_frames:frames,ticks:Math.floor(frames/32)});
const start = performance.now();
send('response.create');
await next('response.created');
assert.equal((await next('response.audio_transcript.delta')).delta,input);
await next('response.audio_transcript.done');
const chunks = [];
let first;
while (true) {
    const event = await next();
    if (event.type === 'response.audio.done') break;
    assert.equal(event.type,'response.audio.delta');
    first ??= performance.now()-start;
    chunks.push(Buffer.from(event.delta,'base64'));
}
const done = (await next('response.done')).response;
assert.equal(done.status,'completed');
assert.deepEqual(Buffer.concat(chunks),pcm);
console.log({ready_ms:ready, client_ms:first, frames:chunks.length, ...done});
send('response.create',{response:{instructions:input}});
const {id} = (await next('response.created')).response;
const cancel = performance.now();
send('response.cancel',{response_id:id});
for (;;) {
    const event = await next();
    assert.notEqual(event.type,'error');
    if (event.type==='response.done') {
        assert.equal(event.response.status,'cancelled');
        console.log({cancel_ms:performance.now()-cancel});
        break;
    }
}
send('input_audio_buffer.clear');
await next('input_audio_buffer.cleared');
socket.close();
await once(socket,'close');
clearTimeout(deadline);
