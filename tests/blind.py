"""Instrument Web Audio in a second tab. No test hooks in the page."""

from playwright.sync_api import expect


def blind_test(page):
    assert page.evaluate("!ctx && !playing")
    page.evaluate("""()=>{
      const random=crypto.getRandomValues.bind(crypto)
      let trial=0
      crypto.getRandomValues=a=>{
        if(a.length!==2)return random(a)
        a[0]=(trial>>1)&1
        a[1]=trial++%2
        return a
      }
      const make=AudioContext.prototype.createGain
      const start=AudioBufferSourceNode.prototype.start
      window.envelopes=[]
      window.starts=[]
      AudioContext.prototype.createGain=function(){
        const node=make.call(this),list=[]
        envelopes.push(list)
        for(const name of ["setValueAtTime","linearRampToValueAtTime"]){
          const f=node.gain[name].bind(node.gain)
          node.gain[name]=(value,time)=>{list.push([value,time,name]);return f(value,time)}
        }
        return node
      }
      AudioBufferSourceNode.prototype.start=function(...args){
        const x=this.buffer.getChannelData(0)
        starts.push([args[0],x.length,x.reduce((sum,y)=>sum+y*y,0),x[0],x[x.length-1]])
        return start.apply(this,args)
      }
    }""")
    page.tap("#blind")
    assert page.evaluate("!ctx && !starts.length")
    expect(page.locator("#guess button").first).to_be_disabled()
    snapshots = []
    for i in range(10):
        for j in [0, 1, 2]:
            page.locator("#listen button").nth(j).tap()
            page.wait_for_timeout(
                90
            )  # Let each 44 ms switch finish before tapping again.
            if i == 0 and j == 0:
                page.wait_for_function(
                    "()=>ctx.state==='running' && ctx.currentTime>.08"
                )
        assert page.evaluate("!playing && !bins.some(x=>x)")
        snapshots.append(page.locator("#trial").inner_html())
        page.locator("#guess button").nth(i % 2 if i < 8 else 1 - i % 2).tap()
    assert len(set(snapshots)) == 1
    expect(page.locator("#abxTitle")).to_have_text("8 / 10 correct")
    expect(page.locator("#verdict")).to_contain_text("56/1024 (5.46875%)")
    starts, events = page.evaluate("[starts,envelopes]")
    assert len(starts) == len(events) == 2
    assert starts[0][:2] == starts[1][:2]
    assert abs(starts[0][2] / starts[1][2] - 1) < 1e-6
    assert all(row[3:] == [0, 0] for row in starts)
    assert len(events[0]) == len(events[1]) == 200
    for i in range(40):
        a, b = [row[i * 5 : i * 5 + 5] for row in events]
        assert [v[1:] for v in a] == [v[1:] for v in b]
        assert [round((v[1] - a[0][1]) * 1000) for v in a] == [0, 18, 26, 44, 45]
        assert a[1][0] == a[2][0] == b[1][0] == b[2][0] == 0
        n, j = divmod(i, 4)
        target = [0, 1, n % 2, 2][j] ^ (n // 2 % 2)
        assert [a[-1][0], b[-1][0]] == [int(target == 0), int(target == 1)]
    print(
        "ABX aligned starts, 40 identical switch schedules, energy ratio",
        starts[0][2] / starts[1][2],
        "8/10 tail 56/1024",
    )
    page.tap("#leave")
