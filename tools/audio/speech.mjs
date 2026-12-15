// Node 22+. Run against the isolated loopback catalog in the Wave 2 lab note.
import assert from 'node:assert/strict';
import { once } from 'node:events';
import { writeFileSync } from 'node:fs';

const root = '127.0.0.1:' + Number(process.argv[2] || 18090);
const output = process.argv[3];
assert(output, 'provide port and a new WAV output path');
const model = 'fish';
const input = process.argv[4] || 'Hello world!';
const deadline = setTimeout(() => { throw Error('speech timed out'); }, 240000);
async function get(path) {
    const r = await fetch('http://' + root + path);
    assert.equal(r.status, 200);
    return r.json();
}
const props = await get('/props');
assert(props.oxe_hints.audio_models.some(m => m.id === model && m.oxe_hints.speech));
const start = performance.now();
const ws = new WebSocket('ws://' + root + '/v1/realtime?model=' + model);
const count = Number(process.argv[5] || 1);
assert(Number.isInteger(count) && count >= 1 && count <= 10);
const turns = [];
let chunks, first, created, sent, pcm, transcript;
function speak() {
    chunks = [];
    first = undefined;
    transcript = '';
    sent = performance.now();
    ws.send(JSON.stringify({type:'response.create', response:{instructions:input}}));
}
ws.onmessage = ({data}) => {
    const event = JSON.parse(data);
    if (event.type === 'session.created') {
        assert.equal(event.session.voice, 'fish');
        created = performance.now();
        speak();
    } else if (event.type === 'response.audio_transcript.delta') {
        transcript += event.delta;
    } else if (event.type === 'response.audio.delta') {
        first ??= performance.now();
        chunks.push(Buffer.from(event.delta,'base64'));
    } else if (event.type === 'response.done') {
        const done = event.response;
        assert.equal(transcript, input);
        assert(Number.isFinite(done.oxe.ttfa_ms) && done.oxe.ttfa_ms > 0);
        assert(Number.isFinite(done.oxe.rtf) && done.oxe.rtf > 0);
        assert.equal(done.status,'completed');
        assert.equal(done.oxe.synthetic,false);
        const current = Buffer.concat(chunks);
        assert.equal(done.usage.output_audio_samples * 2, current.length);
        pcm ??= current;
        assert.deepEqual(current, pcm);
        turns.push({client_ttfa_ms:first-sent, frames:chunks.length, ...done.oxe});
        if (turns.length < count) speak();
        else ws.close();
    } else if (event.type === 'error') throw Error(data);
};
await once(ws,'open');
assert.equal((await get('/_local/status')).active_model, model);
await once(ws,'close');
assert.equal(turns.length, count);
const post = performance.now();
const r = await fetch('http://' + root + '/v1/audio/speech', {
    method:'POST', headers:{'Content-Type':'application/json'},
    body:JSON.stringify({model,voice:'fish',input,response_format:'wav'})
});
assert.equal(r.status,200);
const wav = Buffer.from(await r.arrayBuffer());
const http_ms = performance.now()-post;
assert.equal(wav.toString('ascii',0,4),'RIFF');
assert.equal(wav.readUInt32LE(24),24000);
assert.equal(wav.readUInt32LE(40),pcm.length);
assert.deepEqual(wav.subarray(44),pcm);
let peak = 0, energy = 0;
for (let i=0; i<pcm.length; i+=2) {
    const x = pcm.readInt16LE(i);
    peak = Math.max(peak,Math.abs(x));
    energy += x*x;
}
assert(peak > 0 && peak < 32767);
writeFileSync(output,wav,{flag:'wx',mode:0o600});
console.log({ready_ms:created-start,
    samples:pcm.length/2, rms:Math.sqrt(energy/(pcm.length/2))/32768, peak,
    http_ms, ...(count === 1 ? turns[0] : {turns})});
clearTimeout(deadline);
