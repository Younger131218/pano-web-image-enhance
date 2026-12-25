'use strict';
const assert = require('node:assert/strict');
const {createToneReference, applyToneReference} = require('../js/image-processing.js');
function ramp(width, height, offset, range) {
  const data = new Uint8ClampedArray(width * height * 4);
  for (let i = 0; i < width * height; i++) {
    const v = offset + i % width % range;
    data.set([v, v, v, 255], 4 * i);
  }
  return {width, height, data};
}
const sample = ramp(256, 128, 42, 160);
const ref = createToneReference(sample);
assert.deepEqual(Object.keys(ref), ['p15','p50','p90']);
assert.ok(Object.isFrozen(ref));
assert.throws(() => createToneReference(ramp(128,64,0,4)));
assert.throws(() => createToneReference(ramp(128,64,240,16)));
assert.throws(() => applyToneReference(sample, ref, NaN));
assert.throws(() => applyToneReference(sample, {...ref, p90: 1}, 1));
assert.equal(applyToneReference(sample, ref, 1), 0);
const frame = ramp(131, 65, 8, 52);
frame.data.set([210,80,60,255, 255,255,255,255, 0,0,0,255, 35,20,30,0]);
const original = frame.data.slice();
assert.equal(applyToneReference(frame, ref, 0), 0);
assert.deepEqual(frame.data, original);
assert.ok(applyToneReference(frame, ref, 0.75, {is360:true}) > 0);
assert.deepEqual(frame.data.slice(0,16), original.slice(0,16));
assert.ok(frame.data[132] > original[132]);
for (let i = 16; i < original.length; i += 4) {
  assert.equal(frame.data[i+3], original[i+3]);
  assert.equal(frame.data[i], frame.data[i+1]);
  assert.equal(frame.data[i], frame.data[i+2]);
  assert.ok(frame.data[i] >= original[i] && frame.data[i] < 210);
}
// 同亮度的首尾列在不对称背景上应共享经度邻域。
const pano = ramp(128,64,10,100);
for (let y = 0; y < 64; y++) {
  for (const x of [0,127]) pano.data.set([37,37,37,255],(y*128+x)*4);
}
applyToneReference(pano,ref,1,{is360:true});
assert.ok(Math.abs(pano.data[0] - pano.data[127*4]) <= 2);
console.log('Reference tone tests passed');
