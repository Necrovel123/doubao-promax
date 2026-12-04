"""Store float32 channel scales without changing their bits in a single-file bot."""
import re
import struct
def pack_scales(body):
    signature='static const SchoolPolicy& schoolPolicy()'
    assert body.count(signature)==1
    helper='''template<size_t N> static std::array<float,(N-1)/3> decodeScales(const char16_t (&packed)[N]) {
        static_assert((N-1)%3==0 && sizeof(float)==sizeof(uint32_t));
        std::array<float,(N-1)/3> result{};
        for(size_t i=0;i<result.size();i++){
            uint32_t bits=uint32_t(packed[i*3]-0x4e00)
                | (uint32_t(packed[i*3+1]-0x4e00)<<11)
                | (uint32_t(packed[i*3+2]-0x4e00)<<22);
            std::memcpy(&result[i],&bits,sizeof(bits));
        }
        return result;
    }
'''
    def pack(m):
        vals=[float(x.rstrip('f')) for x in m[2].split(',')]
        payload=''
        for v in vals:
            bits=struct.unpack('<I',struct.pack('<f',v))[0]
            payload+=''.join(chr(0x4e00+((bits>>shift)&2047)) for shift in (0,11,22))
        return 'static const auto '+m[1]+'=decodeScales(u"'+payload+'");'
    body,count=re.subn(r'static constexpr float (sc[012]|scale)\[\]=\{([+\-0-9.eEf,]+)\};',pack,body)
    assert count>=3
    return '#include <cstring>\n'+body.replace(signature,helper+signature)

