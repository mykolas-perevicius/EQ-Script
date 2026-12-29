import numpy as np
import soundfile as sf
from playwright.sync_api import expect


def features(page, root):
    page.tap("#undo")
    expect(page.locator("#hz")).to_have_value("1800")
    expect(page.locator("#gain")).to_have_value("3.5")
    page.tap("#link")
    link = page.input_value("#address")
    assert len(link) < 220 and link.endswith("0,1800,3.5,1_2,6500,-4,1")
    page.tap("#reset")
    page.evaluate("(link)=>{location.hash=link.split('#')[1]}", link)
    expect(page.locator(".point")).to_have_count(4)
    page.locator(".bands .band").nth(2).tap()
    expect(page.locator("#gain")).to_have_value("3.5")

    # Reproduce a two-finger spread using standard touch pointer events.
    page.evaluate("""()=>{
    const plot=document.querySelector('#plot')
    function send(type,id,x){
      plot.dispatchEvent(new PointerEvent(type,{pointerType:'touch',bubbles:true,pointerId:id,clientX:x,clientY:40}))
    }
    send('pointerdown',1,20);send('pointerdown',2,70);send('pointermove',2,120)
    send('pointerup',1,20);send('pointerup',2,120)
    }""")
    expect(page.locator("#q")).to_have_value("2")
    page.tap("#undo")
    expect(page.locator("#q")).to_have_value("1")
    assert (
        page.evaluate("getComputedStyle(document.querySelector('#plot')).touchAction")
        == "none"
    )

    page.tap("#game")
    page.tap("#plain")
    page.tap("#hiddenEQ")
    for i in range(6):
        page.locator(f'#answers button[value="{page.evaluate("answer")}"]').tap()
        expect(page.locator("#score")).to_have_text(f"{i + 1} / {i + 1} correct")
        page.tap("#next")
    expect(page.locator("#answers button")).to_have_count(9)
    assert page.evaluate("localStorage.getItem('ear-v1')") == "[6,6]"
    page.tap("#close")

    # A synthetic MediaStream exercises mic lifecycle without accessing hardware.
    page.evaluate("""()=>{
      window.calls=0
      window.generator=new AudioContext()
      generator.resume()
      window.fake=generator.createMediaStreamDestination()
      window.osc=generator.createOscillator()
      osc.connect(fake);osc.start()
      Object.defineProperty(navigator.mediaDevices,'getUserMedia',{configurable:true,value:async()=>{
        calls++
        if(calls>1)throw Error('Permission denied')
        return fake.stream
      }})
    }""")
    assert page.evaluate("!stream && !micAnalyser")
    page.tap("#mic")
    expect(page.locator("#notice")).to_contain_text("Live microphone")
    print(
        "mic and generator",
        page.evaluate("()=>[ctx.state,generator.state,mute.gain.value,stream.active]"),
    )
    page.wait_for_function(
        "()=>micAnalyser && mute.gain.value===0 && bins.some(x=>x>0)"
    )
    page.tap("#mic")
    page.evaluate("osc.stop();generator.close()")
    assert page.evaluate(
        "!micAnalyser && fake.stream.getTracks()[0].readyState==='ended'"
    )
    page.tap("#mic")
    expect(page.locator("#notice")).to_contain_text("unavailable")
    # Verify suggested settings improve a known spectral tilt.
    noise = np.random.default_rng(3).uniform(-0.2, 0.2, 44100)
    for name, data in [
        ("noise", noise),
        ("tilt", np.convolve(noise, [0.5, 0.5], mode="same")),
        ("sine", np.sin(np.arange(44100) * 2 * np.pi * 440 / 44100) * 0.25),
    ]:
        sf.write(root / (name + ".wav"), data, 44100)
    page.locator("#file").set_input_files(root / "noise.wav")
    expect(page.locator("#name")).to_contain_text("noise.wav")
    with page.expect_file_chooser() as chooser:
        page.tap("#match")
    chooser.value.set_files(root / "tilt.wav")
    expect(page.locator("#apply")).to_be_enabled()
    page.locator("#strength").press("Home")
    page.locator("#strength").press("End")
    page.tap("#apply")
    assert page.evaluate("bands.length===6 && bands[5].gain<bands[0].gain")
    expect(page.locator("#save")).to_be_enabled()
    # Compare the low-to-high balance of the actual matched output.
    before, after = page.evaluate("""()=>{
      const balance=b=>{
        const levels=profile(b,[80,200,500,1250,3150,8000])
        return levels[5]-levels[0]
      }
      return [balance(source),balance(result.buf)]
    }""")
    assert after < before
    page.locator("#reference").set_input_files(root / "sine.wav")
    expect(page.locator("#warning")).to_contain_text("Too different")
    page.tap("#dismiss")

    # Use a stand-in share sheet and check user activation and WAV payload.
    page.evaluate("""()=>{
      const save=document.getElementById("save")
      window.inClick=false
      save.addEventListener("click",event=>{window.inClick=event.isTrusted},{capture:true,once:true})
      save.addEventListener("click",()=>{window.inClick=false},{once:true})
      Object.defineProperty(navigator,'canShare' ,{configurable:true,value:()=>true})
      Object.defineProperty(navigator,'share',{configurable:true,value:async({files})=>{
        window.shared=[files[0].type,files[0].size,window.inClick,navigator.userActivation?.isActive,navigator.maxTouchPoints]
      }})
    }""")
    page.tap("#save")
    page.wait_for_function("() => !!window.shared")
    shared = page.evaluate("window.shared")
    print("share MIME, bytes, trusted click, activation, touch points", shared)
    assert shared[:4] == ["audio/wav", 88244, True, True], shared
    page.evaluate("delete navigator.share;delete navigator.canShare")
