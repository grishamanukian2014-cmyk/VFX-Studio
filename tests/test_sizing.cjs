const assert = require('node:assert/strict');
const {fromFile} = require('../web/sizing.js');

assert.deepEqual(fromFile(270, 480, 16, 1920, 1920), {width: 272, height: 480});
assert.deepEqual(fromFile(512, 512, 16, 1920, 1920), {width: 512, height: 512});
assert.deepEqual(fromFile(3840, 2160, 16, 1920, 1920), {width: 1920, height: 1088});
for (const [width, height, multiple] of [[160,90,16], [1080,1920,16], [270,480,32], [33,99,8]]) {
  const size = fromFile(width, height, multiple, 1920, 1920);
  assert.ok(size, 'A compatible size should exist');
  assert.equal(size.width % multiple, 0);
  assert.equal(size.height % multiple, 0);
  assert.ok(size.width <= 1920 && size.height <= 1920);
  assert.ok(Math.abs((width/height)/(size.width/size.height)-1) <= .02, 'Must pass the engine aspect-ratio check');
}
assert.equal(fromFile(0,480,16,1920,1920), null);
assert.equal(fromFile(1,100000,16,1920,1920), null);
console.log('Automatic sizing: portrait, landscape, 4K, small clips and backend-specific alignment passed.');
