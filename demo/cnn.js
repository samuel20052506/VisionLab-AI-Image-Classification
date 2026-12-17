/* Offline inference: the same convolution, max pooling and dense layers as digit_cnn.py. */
(function(root) {
  function dense(input, weights, bias, relu) {
    return bias.map((b,j) => {
      let n=b;
      for(let i=0;i<input.length;i++) n+=input[i]*weights[i][j];
      return relu?Math.max(0,n):n;
    });
  }
  function predict(pixels,w) {
    if(pixels.length!==8 || pixels.some(row=>row.length!==8)) throw Error('Expected an 8×8 grayscale image.');
    const conv=Array.from({length:8},()=>Array.from({length:8},()=>Array(12).fill(0)));
    for(let r=0;r<8;r++) for(let c=0;c<8;c++) for(let f=0;f<12;f++) {
      let v=w.conv_b[f];
      for(let dr=-1;dr<=1;dr++) for(let dc=-1;dc<=1;dc++){
        const rr=r+dr,cc=c+dc;
        if(rr>=0&&rr<8&&cc>=0&&cc<8) v+=pixels[rr][cc]*w.conv_w[(dr+1)*3+dc+1][f];
      }
      conv[r][c][f]=Math.max(0,v);
    }
    const flattened=[];
    for(let r=0;r<8;r+=2) for(let c=0;c<8;c+=2) for(let f=0;f<12;f++)
      flattened.push(Math.max(conv[r][c][f],conv[r+1][c][f],conv[r][c+1][f],conv[r+1][c+1][f]));
    const h=dense(flattened,w.dense_w,w.dense_b,true);
    const logits=dense(h,w.out_w,w.out_b,false),max=Math.max(...logits);
    const ex=logits.map(v=>Math.exp(v-max)),sum=ex.reduce((a,b)=>a+b,0);
    return ex.map(v=>v/sum);
  }
  root.predictDigit=predict;
  if(typeof module!=='undefined') module.exports={predict};
})(typeof window!=='undefined'?window:globalThis);
