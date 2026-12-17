const assert=require('node:assert/strict');
global.window={};require('../demo/model_data.js');
const {predict}=require('../demo/cnn.js');
for(const s of window.CNN_DATA.samples){const p=predict(s.pixels,window.CNN_DATA.weights);assert.equal(p.indexOf(Math.max(...p)),s.prediction);assert.ok(Math.abs(p.reduce((a,b)=>a+b,0)-1)<1e-9)}
console.log(`Passed: JavaScript inference matches Python on ${window.CNN_DATA.samples.length} held-out samples.`);
