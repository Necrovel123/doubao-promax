import re,struct
def encode_arrays(s):
    def literal(values):
        nums=[float(y.rstrip('f')) for y in values.split(',')]
        chars=[]
        for n in nums:
            v=struct.unpack('<I',struct.pack('<f',n))[0]
            chars.extend(chr(0x4e00+((v>>k)&2047)) for k in (0,11,22))
        return 'decodeScales(u"'+''.join(chars)+'")'
    def replace(m):
        if len(m[3].split(','))<10 or m[2] in ('ww','bb','head','offset','tuning'):return m[0]
        return 'static const std::array<float,'+m[1]+'> '+m[2]+'='+literal(m[3])+';'
    numeric=r'([-+\d.eEf,]+)'
    s=re.sub(r'static constexpr std::array<float,(\d+)> (\w+)\s*=\s*\{'+numeric+r'\};',replace,s)
    s=re.sub(r'(n\.(?:mean|scale|b0|b1|b2))=\{'+numeric+r'\};',lambda m:m[1]+'='+literal(m[2])+';',s)
    # Static class members need inline storage for runtime decoding in C++17.
    for name in ('hb1','hb3'):
        s=s.replace('    static const std::array<float,64> '+name+'=decode','    inline static const std::array<float,64> '+name+'=decode')
    return s

