"""Compare a physical four-microphone OFF WAV (or METER log) with an ON METER log.

No board access, source-file playback, MP3 lookup, or learned predictor is used.
OFF/ON powers are physical microphone RMS measurements. A reference WAV may be
an actual four-microphone OFF recording, never the original playback source.
Use --raw when collecting logs so METER rows are retained.
"""
from dataclasses import dataclass,field
from pathlib import Path
import argparse
import json
import math
import re
import hashlib
import numpy as np

RMS = ('ref_rms','error_rms','ref_wide_rms','error_wide_rms')
FLOATS = RMS+('gate_fraction','drive_fraction','drive_peak')
INTS = ('end','n','ref','error','mixed','dropped')


@dataclass
class Meter:
    fs: int
    rows: list
    source: str
    metadata: dict=field(default_factory=dict)
    native_power: dict=field(default_factory=dict,repr=False)


def read_log(path, fs=None):
    payload=Path(path).read_bytes()
    lines=payload.decode('utf-8-sig',errors='replace').splitlines()
    rates=set();delays=set()
    raw=[]
    for line_no,line in enumerate(lines,1):
        kind,_,tail=line.strip().partition(' ')
        if kind not in ('SD1','METER'):continue
        fields=dict(x.split('=',1) for x in tail.split() if '=' in x)
        if kind=='SD1' and 'fs' in fields:rates.add(int(fields['fs']))
        if kind=='SD1' and 'delay' in fields:delays.add(int(fields['delay']))
        if kind=='METER':raw.append((line_no,fields))
    if not raw:raise ValueError(f'{path}: no METER rows; collect using --raw')
    if len(rates)>1:raise ValueError('Sample rate changed within a log')
    actual=next(iter(rates)) if rates else fs
    if not actual or (fs and actual!=fs):raise ValueError('Missing/inconsistent sample rate; supply --fs only if SD1 is absent')
    rows=[];last=None;origin=None;unwrapped=None;seen=set();last_dropped=None
    for line_no,fields in raw:
        try:
            row={k:float(fields[k]) for k in FLOATS}
            row.update({k:int(fields[k]) for k in INTS})
            row.update(lo=float(fields['lo']),hi=float(fields['hi']),line=line_no)
        except (KeyError,ValueError) as exc:raise ValueError(f'{path}:{line_no}: incomplete METER row') from exc
        if (any(not math.isfinite(row[k]) or row[k]<0 for k in FLOATS)
                or not 0<=row['gate_fraction']<=1 or not 0<=row['drive_fraction']<=1
                or row['n']<=0 or row['ref'] not in range(1,5) or row['error'] not in range(1,5)
                or row['ref']==row['error'] or not 0<row['lo']<row['hi']<actual/2):
            raise ValueError(f'{path}:{line_no}: invalid METER value')
        signature=tuple(row[k] for k in INTS+FLOATS)
        if signature in seen:continue
        seen.add(signature)
        gap=False
        if last is None:
            unwrapped=row['end'];origin=unwrapped-row['n']
        else:
            delta=(row['end']-last)&0xffffffff
            if delta==0 or delta>0x7fffffff:raise ValueError('Counter reset/reordered meter rows; use one board session per log')
            unwrapped+=delta;gap=delta!=row['n']
        row['start']=(unwrapped-row['n']-origin)/actual
        row['end_s']=(unwrapped-origin)/actual
        row['mid']=(row['start']+row['end_s'])/2
        row['good']=(not gap and (last_dropped is None or row['dropped']==last_dropped)
                     and row['n']==round(actual*.25))
        last=row['end'];last_dropped=row['dropped'];rows.append(row)
    configs={(r['ref'],r['error'],r['lo'],r['hi']) for r in rows}
    if len(configs)!=1:raise ValueError('Meter channels or target band changed; split the log first')
    if len(delays)>1:raise ValueError('Digital delay changed within a log')
    return Meter(actual,rows,str(Path(path).resolve()),dict(kind='METER log',origin_frame=origin,
                 digital_delay_frames=next(iter(delays)) if delays else None,
                 sha256=hashlib.sha256(payload).hexdigest(),bytes=len(payload),meter_rows=len(rows)))


def firmware_sos(fs,lo,hi):
    """RBJ Butterworth HP2/LP2: same coefficients and float32 as PredictiveMeter.h."""
    sos=[]
    for hp,hz in ((True,lo),(False,hi)):
        w=2*math.pi*hz/fs;c=math.cos(w);alpha=math.sin(w)/math.sqrt(2);den=1+alpha
        b0=np.float32((1+(c if hp else -c))*.5/den)
        b1=np.float32((-2 if hp else 2)*b0)
        sos.append([b0,b1,b0,1,np.float32(-2*c/den),np.float32((1-alpha)/den)])
    return np.asarray(sos,dtype=np.float32)


def from_physical_wav(path, config):
    from scipy import signal
    from scipy.io import wavfile
    path=Path(path)
    meta=json.loads(Path(str(path)+'.json').read_text(encoding='utf-8-sig'))
    fs,x=wavfile.read(path)
    if (meta.get('mode')!='primary' or meta.get('dropped_frames')!=0 or
            fs!=config.fs or meta.get('sample_rate_hz')!=fs or meta.get('frames')!=len(x) or
            x.dtype!=np.int16 or x.ndim!=2 or x.shape[1]!=4):
        raise ValueError('Reference WAV must be a continuous physical four-channel OFF/primary capture')
    c=config.rows[0];values={}
    if meta.get('ref_channel')!=c['ref'] or meta.get('error_channel')!=c['error']:
        raise ValueError('OFF WAV reference/error metadata differ from ON meter channels')
    delay=config.metadata.get('digital_delay_frames')
    if delay is not None and meta.get('digital_delay_frames')!=delay:
        raise ValueError('OFF WAV and ON digital-delay metadata differ')
    for label,band in (('',(c['lo'],c['hi'])),('_wide',(150,3000))):
        sos=firmware_sos(fs,*band)
        filtered=signal.sosfilt(sos,x[:,[c['ref']-1,c['error']-1]].astype(np.float32),axis=0)
        values['ref'+label]=filtered[:,0];values['error'+label]=filtered[:,1]
    rows=[];n=round(fs*.25);warm=round(fs*.05)
    for a in range(warm,len(x)-n+1,n):
        row=dict(n=n,ref=c['ref'],error=c['error'],lo=c['lo'],hi=c['hi'],good=True,
                 mixed=0,dropped=0,gate_fraction=0.,drive_fraction=0.,drive_peak=0.,
                 start=(a-warm)/fs,end_s=(a+n-warm)/fs,mid=(a+n/2-warm)/fs,line=len(rows)+1)
        # Float32 sequential accumulation mirrors the MCU's power accumulator.
        for key,value in values.items():row[key+'_rms']=float(np.sqrt(np.cumsum(value[a:a+n]**2,dtype=np.float32)[-1]/n))
        rows.append(row)
    if not rows:raise ValueError('Physical OFF capture is shorter than one meter block')
    native={key+'_rms':np.r_[0.,np.cumsum(value.astype(float)**2)] for key,value in values.items()}
    return Meter(fs,rows,str(path.resolve()),dict(kind='physical OFF WAV',origin_frame=warm,
        capture_frames=len(x),digital_delay_frames=meta.get('digital_delay_frames'),
        sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
        filter='firmware RBJ HP2 then LP2, float32 DF2T, native sample rate, zero initial state',
        warmup_discarded_seconds=warm/fs,measurement_assumption='primary sidecar describes OFF speaker-silent physical capture; no DAC telemetry exists in this WAV',
        native_window_rms='double accumulation of float32 filtered samples; avoids 250ms rebinning error'),native)


def arrays(meter,key):return np.array([r[key] for r in meter.rows])
def log_level(x):return 20*np.log10(np.maximum(x,1e-9))
def correlation(a,b):
    if len(a)<3 or min(np.std(a),np.std(b))<1e-8:return -1.
    return float(np.corrcoef(a,b)[0,1])


def source_floor(meter, override=None):
    if override is not None:
        if not math.isfinite(override) or override<=0:raise ValueError('Source floor must be positive finite PCM RMS counts')
        return float(override)
    refs=arrays(meter,'ref_rms')
    return max(8.,2*float(np.percentile(refs,10)))


def alignment(off,on,off_floor,on_floor,template=False):
    t0,t1=arrays(off,'mid'),arrays(on,'mid')
    a,b=arrays(off,'ref_rms'),arrays(on,'ref_rms')
    aw,bw=arrays(off,'ref_wide_rms'),arrays(on,'ref_wide_rms')
    good0=arrays(off,'good').astype(bool);good1=arrays(on,'good').astype(bool)
    off_silent=(arrays(off,'drive_fraction')==0) & (arrays(off,'drive_peak')==0)
    active0=good0 & off_silent & (a>=off_floor);active1=good1 & (b>=on_floor)
    needed=max(12,math.ceil(.5*min(active0.sum(),active1.sum())))
    if min(active0.sum(),active1.sum())<12:raise ValueError('Too few active source blocks; include quiet lead-in or specify the measured source floor')
    hop=float(np.median(np.diff(t0)))
    def at(offset):
        times=t1+offset
        pred=np.interp(times,t0,a,left=np.nan,right=np.nan)
        pw=np.interp(times,t0,aw,left=np.nan,right=np.nan)
        nearby=np.clip(np.searchsorted(t0,times),0,len(t0)-1)
        keep=active1 & (pred>=off_floor) & np.isfinite(pred) & active0[nearby]
        if keep.sum()<needed:return None
        x,y=log_level(pred[keep]),log_level(b[keep])
        # Exclude source onset/offset as the sole identity evidence.
        if min(np.std(x),np.std(y))<.35:return None
        c=correlation(x,y);cw=correlation(log_level(pw[keep]),log_level(bw[keep]))
        indices=np.flatnonzero(keep);half=len(indices)//2
        split=[correlation(log_level(pred[ii]),log_level(b[ii])) for ii in (indices[:half],indices[half:])]
        return dict(offset_s=float(offset),score=.65*c+.35*cw,corr_target=c,corr_wide=cw,
                    split_correlations=split,blocks=int(keep.sum()))
    coarse=[at(v) for v in np.arange(t0[0]-t1[-1],t0[-1]-t1[0]+hop,hop)]
    coarse=[v for v in coarse if v]
    if not coarse:raise ValueError('Source envelope is too uniform/short or overlap is insufficient; alignment is not identifiable')
    best=max(coarse,key=lambda v:v['score'])
    fine=[at(v) for v in np.arange(best['offset_s']-hop,best['offset_s']+hop+.001,.025)]
    fine=[v for v in fine if v]
    best=max(fine+coarse,key=lambda v:v['score'])
    alternatives=[v['score'] for v in coarse if abs(v['offset_s']-best['offset_s'])>.75]
    margin=best['score']-max(alternatives,default=-1)
    close=[v['offset_s'] for v in fine if v['score']>=best['score']-.02]
    uncertainty=max(hop/2,(max(close)-min(close))/2 if close else hop/2)
    best.update(unique_margin=margin,timing_uncertainty_s=uncertainty,
                evidence='physical-reference-envelope' if template else 'OFF/ON reference-envelope')
    if best['score']<.80 or min(best['split_correlations'])<.55 or margin<.04 or uncertainty>.4:
        raise ValueError('Uncertain same-source timing; no attenuation number reported: '+json.dumps(best))
    return best


def overlap_power(off,start,end,key,floor):
    covered=0.;power=0.
    for r in off.rows:
        overlap=max(0.,min(end,r['end_s'])-max(start,r['start']))
        if overlap<=0:continue
        # Zero-weight OFF can still have a positive classifier lease.
        clean=(r['good'] and not r['mixed'] and r['gate_fraction'] in (0.,1.) and r['drive_fraction']==0
               and r['drive_peak']==0 and r['ref_rms']>=floor)
        if not clean:return None
        covered+=overlap;power+=overlap*r[key]**2
    if covered<end-start-1e-5:return None
    if off.native_power:
        # Native samples allow exact rebinning after alignment. Frame rounding is
        # at most one sample; the much larger envelope timing ambiguity is separate.
        a=round(start*off.fs)+off.metadata['origin_frame']
        b=round(end*off.fs)+off.metadata['origin_frame']
        prefix=off.native_power[key]
        if a<0 or b>=len(prefix) or b<=a:return None
        return float((prefix[b]-prefix[a])/(b-a))
    return power/covered


def compare(off,on,off_floor=None,on_floor=None,reference=None):
    if off.fs!=on.fs:raise ValueError('OFF/ON sample rates differ')
    keys=('ref','error','lo','hi')
    if any(off.rows[0][k]!=on.rows[0][k] for k in keys):raise ValueError('OFF/ON channel or target-band settings differ')
    f0=source_floor(off,off_floor);f1=source_floor(on,on_floor)
    match=alignment(off,on,f0,f1)
    template_matches=None
    if reference:
        # A cropped physical primary WAV may contain no quiet prelude.
        floor_ref=min(8.,float(np.percentile(arrays(reference,'ref_rms'),10))*.5)
        ro=alignment(reference,off,floor_ref,f0,True)
        rn=alignment(reference,on,floor_ref,f1,True)
        predicted=rn['offset_s']-ro['offset_s']
        if abs(predicted-match['offset_s'])>max(.25,ro['timing_uncertainty_s']+rn['timing_uncertainty_s']):
            raise ValueError('Physical reference and direct OFF/ON alignment disagree')
        template_matches=dict(off=ro,on=rn,derived_offset_s=predicted)
    paired=[];excluded={}
    def reject(reason):excluded[reason]=excluded.get(reason,0)+1
    for row_index,r in enumerate(on.rows):
        if not r['good']:reject('discontinuous_meter');continue
        if r['mixed'] or r['gate_fraction']<.999:reject('mixed_or_gate_off');continue
        if r['drive_fraction']<.95:reject('partial_or_zero_actual_drive');continue
        if r['drive_peak']>=4096:reject('DAC_clipped');continue
        if r['ref_rms']<f1:reject('noise_only');continue
        prev=on.rows[row_index-1] if row_index else None
        if (prev is None or not prev['good'] or prev['mixed'] or prev['gate_fraction']<.999
                or prev['drive_fraction']<.95 or prev['drive_peak']>=4096):
            reject('first_block_after_drive_transition');continue
        start=r['start']+match['offset_s'];end=r['end_s']+match['offset_s']
        # Matching interval and uncertainty guard must lie entirely inside
        # clean, source-active OFF blocks. Never count silence as attenuation.
        guard=match['timing_uncertainty_s']
        if overlap_power(off,start-guard,end+guard,'ref_rms',f0) is None:
            reject('OFF_boundary_noise_gate_or_gap');continue
        base={k:overlap_power(off,start,end,k,f0) for k in RMS}
        if any(v is None for v in base.values()):reject('OFF_incomplete');continue
        paired.append(dict(on_start_s=r['start'],on_end_s=r['end_s'],off_start_s=start,off_end_s=end,
                           gate_fraction=r['gate_fraction'],drive_fraction=r['drive_fraction'],
                           off_power=base,on_power={k:r[k]**2 for k in RMS}))
    if len(paired)<8:raise ValueError(f'Only {len(paired)} clean, fully gated source pairs; need at least8 (2s). Exclusions: {excluded}')
    metrics={}
    for key in RMS:
        a=np.array([r['off_power'][key] for r in paired]);b=np.array([r['on_power'][key] for r in paired])
        differences=10*np.log10(np.maximum(a,1e-30)/np.maximum(b,1e-30))
        metrics[key]=dict(off_rms_counts=float(np.sqrt(a.mean())),on_rms_counts=float(np.sqrt(b.mean())),
            reduction_db=float(10*np.log10(a.mean()/b.mean())),
            per_block_reduction_db_median=float(np.median(differences)),
            per_block_reduction_db_p10_p90=np.percentile(differences,[10,90]).tolist())
    reference_change=metrics['ref_wide_rms']['reduction_db']
    # Evaluate the identical accepted ON blocks against plausible OFF timing
    # shifts. This is timing sensitivity, NOT a statistical confidence interval.
    sensitivity={}
    for key in RMS:
        estimates=[]
        for shift in np.linspace(-match['timing_uncertainty_s'],match['timing_uncertainty_s'],9):
            a=[overlap_power(off,p['off_start_s']+shift,p['off_end_s']+shift,key,f0) for p in paired]
            if all(v is not None for v in a):
                b=[p['on_power'][key] for p in paired]
                estimates.append(float(10*np.log10(np.mean(a)/np.mean(b))))
        sensitivity[key]=[min(estimates),max(estimates)] if estimates else None
    # An OFF portion of the ON replay can reveal cross-replay level differences.
    # It samples different times from the driven portion, so is diagnostic only.
    baseline=[]
    for i,r in enumerate(on.rows):
        prev=on.rows[i-1] if i else None
        if (not prev or not r['good'] or r['mixed'] or r['gate_fraction']!=0 or
            r['drive_fraction']!=0 or r['drive_peak']!=0 or r['ref_rms']<f1 or
            prev['drive_fraction']!=0 or prev['gate_fraction']!=0):continue
        start=r['start']+match['offset_s'];end=r['end_s']+match['offset_s']
        guard=match['timing_uncertainty_s']
        if overlap_power(off,start-guard,end+guard,'ref_rms',f0) is None:continue
        base={k:overlap_power(off,start,end,k,f0) for k in RMS}
        if any(v is None for v in base.values()):continue
        baseline.append(dict(off=base,on={k:r[k]**2 for k in RMS}))
    repeat_check=dict(blocks=len(baseline),seconds=len(baseline)*round(off.fs*.25)/off.fs,
        interpretation='Same ON replay before/after actual drive, diagnostic only; different source times from driven windows. This does not estimate repeated-trial uncertainty.')
    if len(baseline)>=4:
        repeat_check['OFF_minus_ON_silent_db']={k:float(10*np.log10(np.mean([r['off'][k] for r in baseline])/np.mean([r['on'][k] for r in baseline]))) for k in RMS}
    if off.native_power:
        for pair in paired:
            pair['off_wav_start_s']=pair['off_start_s']+off.metadata['origin_frame']/off.fs
            pair['off_wav_end_s']=pair['off_end_s']+off.metadata['origin_frame']/off.fs
    return dict(off=off.source,on=on.source,sample_rate_hz=off.fs,
        reference_channel=off.rows[0]['ref'],error_channel=off.rows[0]['error'],
        target_band_hz=[off.rows[0]['lo'],off.rows[0]['hi']],wide_band_hz=[150,3000],
        alignment=match,physical_reference_matches=template_matches,
        off_measurement=off.metadata,on_measurement=on.metadata,
        uncertainty=dict(timing_shift_sensitivity_db=sensitivity,
            native_OFF_boundary_rounding_s=(1/off.fs if off.native_power else None),
            repeatability='Not estimated: one OFF and one ON replay cannot establish precise sub-dB repeatable cancellation. Within-replay block spread and timing sensitivity are not trial-to-trial uncertainty.',
            silent_portion_repeat_check=repeat_check),
        source_floor_counts=dict(off=f0,on=f1),paired_blocks=len(paired),
        paired_seconds=sum(r['on_end_s']-r['on_start_s'] for r in paired),excluded=excluded,metrics=metrics,
        reference_change_warning=abs(reference_change)>1.,
        interpretation='Positive dB means lower physically recorded microphone RMS on matched source intervals. Gate fraction is a request; drive fraction counts actual nonzero delayed DAC commands. Zero-weight OFF may have gate=1 but must have drive=0. J1 is not used to normalize J2 because feedback can contaminate J1. Envelope alignment supports timing but does not cryptographically identify the source or verify unchanged phone gain/geometry. One repeat is not general cancellation proof.',
        pairs=paired)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('off',type=Path);p.add_argument('on',type=Path)
    p.add_argument('--fs',type=int);p.add_argument('--reference-wav',type=Path)
    p.add_argument('--source-floor-counts',type=float)
    p.add_argument('--details',action='store_true')
    p.add_argument('--output',type=Path,help='Write UTF-8 JSON report instead of stdout')
    a=p.parse_args()
    try:
        on=read_log(a.on,a.fs)
        off=from_physical_wav(a.off,on) if a.off.suffix.lower()=='.wav' else read_log(a.off,a.fs)
        reference=from_physical_wav(a.reference_wav,off) if a.reference_wav else None
        r=compare(off,on,a.source_floor_counts,a.source_floor_counts,reference)
        if not a.details:r.pop('pairs')
        payload=json.dumps(r,indent=2,ensure_ascii=False,allow_nan=False)+'\n'
        if a.output:a.output.write_text(payload,encoding='utf-8')
        else:print(payload,end='')
    except (ValueError,OSError,KeyError) as exc:p.exit(2,str(exc)+'\n')


if __name__=='__main__':main()
