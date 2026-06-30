#!/usr/bin/env python3
"""Faithful demux of an rtp-aec capture .bin -> mic.wav + lpb.wav (16k mono).

Reconstructs each stream by CONCATENATING packets in arrival order (each L16
packet is a contiguous 20ms chunk; WiFi delivers them bursty but lossless), which
is exactly what the live ASR/DTLN path sees. Placing by arrival timestamp instead
zero-fills the jitter gaps and shreds the audio (~34% zeros) -- do NOT do that.
Streams are aligned by first-packet arrival so the echo timing is preserved.
Usage: demux_smooth.py CAP.bin OUT_PREFIX [region_start_s region_end_s]
"""
import sys, struct, numpy as np, soundfile as sf
def read(path):
    recs={1:[],2:[]}; buf=open(path,'rb').read(); i=0;N=len(buf)
    while i+11<=N:
        tag=buf[i]; t=struct.unpack_from('<Q',buf,i+1)[0]; n=struct.unpack_from('<H',buf,i+9)[0]; i+=11
        if i+2*n>N: break
        s=np.frombuffer(buf,'<i2',n,i).astype(np.float32)/32768.0; i+=2*n
        if tag in recs: recs[tag].append((t,s))
    return recs
def concat(rs): return np.concatenate([s for _,s in rs]) if rs else np.zeros(0,np.float32)
def main():
    cap,outp=sys.argv[1],sys.argv[2]
    recs=read(cap); mic=concat(recs[1]); ref=concat(recs[2])
    mt0=recs[1][0][0] if recs[1] else 0; rt0=recs[2][0][0] if recs[2] else 0
    if mt0<rt0: ref=np.concatenate([np.zeros(int((rt0-mt0)*16000//1_000_000),np.float32),ref])
    elif rt0<mt0: mic=np.concatenate([np.zeros(int((mt0-rt0)*16000//1_000_000),np.float32),mic])
    L=min(len(mic),len(ref)); mic,ref=mic[:L],ref[:L]
    if len(sys.argv)>=5:
        a=int(float(sys.argv[3])*16000); b=int(float(sys.argv[4])*16000); mic,ref=mic[a:b],ref[a:b]
    sf.write(outp+'_mic.wav',mic,16000); sf.write(outp+'_lpb.wav',ref,16000)
    sf.write(outp+'_REVIEW.wav',np.stack([mic,ref],axis=1),16000)
    def rms(x): return float(np.sqrt(np.mean(x**2)+1e-12))
    print("%s: %.1fs  mic_rms=%.3f ref_rms=%.3f  mic_zeros=%.1f%%"%(outp,len(mic)/16000,rms(mic),rms(ref),(np.abs(mic)<1e-9).mean()*100))
main()
