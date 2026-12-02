// SPDX-License-Identifier: BSL-1.0
function det(a){
 a=a.map(r=>r.map(BigInt));let d=1n,sign=1n,n=a.length;
 for(let i=0;i<n-1;i++){
   let k=i;while(k<n&&!a[k][i])k++;if(k===n)return 0n;
   if(k!==i){[a[i],a[k]]=[a[k],a[i]];sign=-sign}
   const pivot=a[i][i];
   for(let j=i+1;j<n;j++){for(let k=i+1;k<n;k++)a[j][k]=(pivot*a[j][k]-a[j][i]*a[i][k])/d;a[j][i]=0n;}
   d=pivot;
 }
 return sign*a[n-1][n-1];
}
function gcd(a,b){return b===0n?(a<0n?-a:a):gcd(b,a%b);}
function rat(a,b){const g=gcd(a,b);a/=g;b/=g;return b===1n?`${a}`:`${a}/${b}`;}
function dot(a,b){return a.reduce((s,x,i)=>s+BigInt(x)*b[i],0n)}
function* faces(n,k,start=0,p=[]){if(k===0){yield p;return}for(let i=start;i<=n-k;i++)yield*faces(n,k-1,i+1,[...p,i]);}
function audit(n){
 let systems=0,feasible=0,zeros=new Set(),hints=[];
 const make=(fn)=>Array.from({length:n},(_,i)=>Array.from({length:n},(_,j)=>fn(i,j)));
 const u=make((i,j)=>+(i===j)),v=make((i,j)=>+(j===(i+1)%n)-+(i===j)),z=make((i,j)=>2*+(i===j)-+(j===(i+n-1)%n));
 for(let m=0;m<2**n;m++){
  let g=[...u,...z.map((r,i)=>r.map(x=>m&(1<<i)?x:-x))];
  let h=make((i,j)=>z.reduce((s,row,t)=>s+(m&(1<<t)?v[t][i]*row[j]+v[t][j]*row[i]:0),0));
  let local=new Map();
  for(let k=0;k<n;k++)for(let f of faces(g.length,k)){
    let a=[u[0].map(()=>1), ...f.map(i=>g[i])];
    let M=[...h.map((r,i)=>[...r,...a.map(x=>x[i])]),...a.map(r=>[...r,...a.map(()=>0)])];
    systems++;let d=det(M);if(!d)continue;
    let x=u.map((_,j)=>det(M.map((r,i)=>r.map((v,k)=>j!==k?v:+(i===n)))));
    if(d<0n){d=-d;x=x.map(t=>-t)}
    if(g.some(row=>dot(row,x)<0n))continue;
    feasible++;let e=dot(x,h.map(row=>dot(row,x)));
    if(e>0n)return {counter:x.map(y=>rat(y,d)),value:rat(e,2n*d*d)};
    if(e===0n){let id=x.map(y=>rat(y,d)).join(",");local.set(id,x);zeros.add(id);}
  }
  for(const [a,x] of local)for(const [b,y] of local)if(a!==b&&dot(x,h.map(r=>dot(r,y)))>=0n)hints.push([m,a,b]);
 }
 return {period:n,systems,feasible,maximum:"0",zeros:[...zeros].sort().map(x=>x.split(",")),hints};
}
const result = [2,3,4,5].map(audit);
if (result.some(row => row.maximum !== "0" || row.hints.length)) throw new Error(JSON.stringify(result));
console.log(JSON.stringify(result,null,2));
