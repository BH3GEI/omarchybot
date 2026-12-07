"""relay model probe: does the model see the image? (3 coloured blocks at known places; the text gives no hint)"""
import sys,os,time
sys.path.insert(0,'harness')
import llm,numpy as np
img=np.full((240,320,3),235,np.uint8)
img[20:80,20:80]=(20,160,40)      # green top-left
img[150:220,230:300]=(30,60,220)  # blue bottom-right
img[100:140,130:200]=(200,30,200) # magenta centre
Q='List each coloured rectangle in this image with its colour and position (top-left / centre / bottom-right etc). Be brief.'
for m in sys.argv[1:]:
    llm.STATS.update(calls=0,s=0.0,**{'in':0,'out':0});t=time.time()
    try:a=llm.chat([llm.image_block(img),{'type':'text','text':Q}],max_tokens=2000,model=m,retries=1)
    except Exception as e:a='ERR '+repr(e)[:300]
    print(m,'|',a.strip()[:300].replace('\n',' '),'|',round(time.time()-t,1),'s',dict(llm.STATS),flush=True)
