// Shared hybrid forward linear-HDR fragment wrapper template (targetSignature == 3).
// Used by ForwardEntityPassManager (blended/emissive entities, eyes, glint, lightning, sign text,
// translucent particles) and the native-resolution first-person hand pass (upscaledHdr).
// Loaded by HybridEntityShaderPatcher and appended after the patched vanilla/modded _orig_main().

#ifndef _HYBRID_FRAG_OUT
#define _HYBRID_FRAG_OUT fragColor
#endif

// Unified safe upper bound matching common.glsl:B10G11R11_MAX_SAFE (strictly < 64512.0).
const float _HYBRID_HDR_SAFE_MAX = 64000.0;
// Calibrated forward emissive radiance scale (tuned below 7.0 block scale so mob eyes/signs/XP orbs avoid night blow-out).
const float _HYBRID_EMISSIVE_RADIANCE_SCALE = 4.5;

// Exact IEC 61966-2-1 sRGB EOTF (matches common.glsl:srgbToLinear).
vec3 _hybridSrgbToLinear(vec3 _c) {
    _c = max(_c, vec3(0.0));
    return mix(_c / 12.92, pow((_c + 0.055) / 1.055, vec3(2.4)), step(vec3(0.04045), _c));
}

vec3 _hybridSanitizeFwdRgb(vec3 _c) {
    return vec3(
        (isnan(_c.r) || isinf(_c.r)) ? 0.0 : clamp(_c.r, 0.0, _HYBRID_HDR_SAFE_MAX),
        (isnan(_c.g) || isinf(_c.g)) ? 0.0 : clamp(_c.g, 0.0, _HYBRID_HDR_SAFE_MAX),
        (isnan(_c.b) || isinf(_c.b)) ? 0.0 : clamp(_c.b, 0.0, _HYBRID_HDR_SAFE_MAX)
    );
}

vec3 _hybridDimFloor(int _dimMode) {
    if (_dimMode == 1) {
        return vec3(0.037, 0.020, 0.016);
    }
    if (_dimMode == 2) {
        return vec3(0.029, 0.025, 0.041);
    }
    return vec3(0.005);
}

float _hybridFwdBurley(float _nv, float _nl, float _lh, float _r) {
    float _bias = mix(0.0, 0.5, _r);
    float _fac = mix(1.0, 1.0 / 1.51, _r);
    float _fd90 = _bias + 2.0 * _lh * _lh * _r;
    float _cl = clamp(1.0 - _nl, 0.0, 1.0);
    float _cv = clamp(1.0 - _nv, 0.0, 1.0);
    float _fl = 1.0 + (_fd90 - 1.0) * (_cl * _cl * _cl * _cl * _cl);
    float _fv = 1.0 + (_fd90 - 1.0) * (_cv * _cv * _cv * _cv * _cv);
    return _fl * _fv * _fac;
}

vec3 _hybridFwdFresnel(float _cosTheta, vec3 _f0) {
    float _c = clamp(1.0 - _cosTheta, 0.0, 1.0);
    float _c2 = _c * _c;
    return _f0 + (vec3(1.0) - _f0) * (_c2 * _c2 * _c);
}

vec2 _hybridFwdEnvBrdf(float _r, float _nv) {
    const vec4 _c0 = vec4(-1.0, -0.0275, -0.572, 0.022);
    const vec4 _c1 = vec4( 1.0,  0.0425,  1.04, -0.04);
    vec4 _rv = clamp(_r, 0.02, 1.0) * _c0 + _c1;
    float _a004 = min(_rv.x * _rv.x, exp2(-9.28 * clamp(_nv, 0.0, 1.0))) * _rv.x + _rv.y;
    return clamp(vec2(-1.04, 1.04) * _a004 + _rv.zw, vec2(0.0), vec2(1.0));
}

// Height-correlated Smith GGX + symmetric Kulla-Conty multi-scattering direct specular BRDF * NdotL.
// Expects perpendicular incident irradiance E = PI * (E/PI).
vec3 _hybridFwdGgx(vec3 _n, vec3 _v, vec3 _l, float _r, vec3 _f0) {
    float _nl = max(dot(_n, _l), 0.0);
    float _nv = max(dot(_n, _v), 1e-4);
    if (_nl <= 0.0) return vec3(0.0);
    vec3 _hr = _v + _l;
    float _hl2 = dot(_hr, _hr);
    if (_hl2 <= 1e-8) return vec3(0.0);
    vec3 _h = _hr * inversesqrt(_hl2);
    float _nh = max(dot(_n, _h), 0.0);
    float _vh = max(dot(_v, _h), 0.0);
    float _rc = clamp(_r, 0.04, 1.0);
    float _a = _rc * _rc;
    float _a2 = _a * _a;
    float _dn = _nh * _nh * (_a2 - 1.0) + 1.0;
    float _D = _a2 / max(3.14159265 * _dn * _dn, 1e-6);
    // Height-correlated Smith GGX visibility: G2(V, L) / (4 * NdotV * NdotL)
    float _lamV = _nl * sqrt(_nv * _nv * (1.0 - _a2) + _a2);
    float _lamL = _nv * sqrt(_nl * _nl * (1.0 - _a2) + _a2);
    float _vis = 0.5 / max(_lamV + _lamL, 1e-5);
    vec3 _F = _hybridFwdFresnel(_vh, _f0);

    vec2 _dfgV = _hybridFwdEnvBrdf(_rc, _nv);
    vec2 _dfgL = _hybridFwdEnvBrdf(_rc, _nl);
    float _eV = clamp(_dfgV.x + _dfgV.y, 0.05, 1.0);
    float _eL = clamp(_dfgL.x + _dfgL.y, 0.05, 1.0);
    float _eAvg = clamp(1.0 - 0.55 * _rc, 0.15, 0.999);
    float _omEAvg = max(1.0 - _eAvg, 1e-4);
    float _fMsGeom = ((1.0 - _eV) * (1.0 - _eL)) / (3.14159265 * _omEAvg);
    vec3 _fAvg = _f0 * (20.0 / 21.0) + vec3(1.0 / 21.0);
    vec3 _fMs = ((_fAvg * _fAvg * _eAvg) / max(vec3(1.0) - _fAvg * _omEAvg, vec3(1e-4))) * _fMsGeom;

    return clamp((_F * (_D * _vis) + _fMs) * _nl, vec3(0.0), vec3(24.0));
}

void main() {
#ifdef HYBRID_DISCARD_SHADOW
    if (HybridRenderSize4.x >= -1.0) {
        discard;
    }
    _HYBRID_FRAG_OUT = vec4(0.0);
    _orig_main();
    _fwdHdrColor = _HYBRID_FRAG_OUT;
#else
#ifdef HYBRID_HAS_CAMREL_POS
    vec3 _camRel = _hybridCamRelPos;
#else
    vec2 _uv = gl_FragCoord.xy / max(HybridRenderSize4.xy, vec2(1.0));
    vec4 _clip = vec4(_uv.x * 2.0 - 1.0, 1.0 - _uv.y * 2.0, gl_FragCoord.z, 1.0);
    vec4 _worldH = InvCurrMVP * _clip;
    float _wSafe = abs(_worldH.w) > 1e-6 ? _worldH.w : 1e-6;
    vec3 _camRel = _worldH.xyz / _wSafe;
#endif
    // Screen-space derivatives MUST precede _orig_main() (which may discard on alpha cutout).
    vec3 _dpdx = dFdx(_camRel);
    vec3 _dpdy = dFdy(_camRel);
    _HYBRID_FRAG_OUT = vec4(0.0);
    _orig_main();
    vec3 _albedoLin = _hybridSrgbToLinear(_HYBRID_FRAG_OUT.rgb);
    float _outAlpha = _HYBRID_FRAG_OUT.a;
#ifdef HYBRID_OPAQUE_ALPHA
    _outAlpha = 1.0;
#endif

    vec3 _hdr = _albedoLin;
    int _dimMode = int(HybridForwardSkyAmb.w + 0.5);
    vec3 _dimFloor = _hybridDimFloor(_dimMode);
    float _skyLight = 1.0;
    float _blockLight = 0.0;
#ifdef HYBRID_HAS_UV2_SKYLIGHT
    _skyLight = clamp(_hybridSkyLight, 0.0, 1.0);
    _blockLight = clamp(_hybridBlockLight, 0.0, 1.0);
#elif defined(HYBRID_HAS_LIGHTMAP)
    _skyLight = clamp((lightMapColor.b - 0.05) / 0.90, 0.0, 1.0);
    _blockLight = clamp((lightMapColor.r - 0.05) / 0.90, 0.0, 1.0);
#endif

#if defined(HYBRID_IS_EYES)
    if (_HYBRID_FRAG_OUT.a < 0.05 || dot(_HYBRID_FRAG_OUT.rgb, vec3(1.0)) < 0.03) {
        discard;
    }
    _hdr = _albedoLin * (_HYBRID_EMISSIVE_RADIANCE_SCALE * 1.6);
    _outAlpha = clamp(max(_HYBRID_FRAG_OUT.a, max(_HYBRID_FRAG_OUT.r, max(_HYBRID_FRAG_OUT.g, _HYBRID_FRAG_OUT.b))), 0.0, 1.0);
#elif defined(EMISSIVE)
    if (_HYBRID_FRAG_OUT.a < 0.05 || dot(_HYBRID_FRAG_OUT.rgb, vec3(1.0)) < 0.02) {
        discard;
    }
    _hdr = _albedoLin * (_HYBRID_EMISSIVE_RADIANCE_SCALE * 1.2);
    _outAlpha = max(_outAlpha, clamp(max(_HYBRID_FRAG_OUT.r, max(_HYBRID_FRAG_OUT.g, _HYBRID_FRAG_OUT.b)), 0.0, 1.0));
#elif defined(HYBRID_FULL_EMISSIVE)
    _hdr = _albedoLin * _HYBRID_EMISSIVE_RADIANCE_SCALE;
    _outAlpha = max(_outAlpha, clamp(max(_HYBRID_FRAG_OUT.r, max(_HYBRID_FRAG_OUT.g, _HYBRID_FRAG_OUT.b)), 0.0, 1.0));
#elif defined(HYBRID_IS_GLINT)
    float _glintMask = max(_albedoLin.r, max(_albedoLin.g, _albedoLin.b));
    if (_glintMask < 1e-4) {
        discard;
    }
    vec3 _gN = cross(_dpdx, _dpdy);
    float _gNLen = length(_gN);
    float _gVLen = length(_camRel);
    float _gNdotV = 0.5;
    if (_gNLen > 1e-10 && _gVLen > 1e-4) {
        _gN /= _gNLen;
        vec3 _gV = -_camRel / _gVLen;
        _gNdotV = abs(dot(_gN, _gV));
    }
    float _iridPhase = texCoord0.x * 10.0 + texCoord0.y * 8.0 + _gNdotV * 3.14159265;
    float _shimmer = 0.5 + 0.5 * sin(_iridPhase);
    float _cyanHint = 0.5 + 0.5 * cos(_iridPhase * 0.73 + 1.15);
    vec3 _iridCol = mix(vec3(0.62, 0.24, 1.0), vec3(0.88, 0.32, 0.95), _shimmer);
    _iridCol = mix(_iridCol, vec3(0.32, 0.65, 1.0), _cyanHint * 0.28);
    vec3 _glintBase = mix(_albedoLin, _iridCol * _glintMask, 0.68);
    // BlendFunction.GLINT uses (SRC_COLOR, ONE) => dst += src * src.
    // Output sqrt(targetHdr) so GPU hardware adds exact subtle linear HDR radiance.
    vec3 _glintTargetHdr = _glintBase * mix(0.22, 0.58, _shimmer);
    _hdr = sqrt(max(_glintTargetHdr, vec3(0.0)));
    _outAlpha = clamp(max(_glintTargetHdr.r, max(_glintTargetHdr.g, _glintTargetHdr.b)) * 0.55, 0.0, 0.60);
#elif defined(HYBRID_IS_LINES)
    _hdr = _albedoLin;
#elif defined(HYBRID_IS_PARTICLE) || defined(HYBRID_IS_TEXT)
    float _sunGate = (_dimMode == 0) ? smoothstep(0.15, 0.85, _skyLight) : 0.0;
    float _skyGate = (_dimMode == 0) ? smoothstep(0.05, 0.90, _skyLight) : 1.0;
    vec3 _sunIrr = HybridForwardSunCol.rgb * (HybridForwardSunDir.w * 0.62 * _sunGate);
    vec3 _ambIrr = HybridForwardSkyAmb.rgb * _skyGate + _dimFloor;
    vec3 _blkIrr = HybridForwardBlockCol.rgb * (pow(_blockLight, 2.2) * 1.15);
    vec3 _dynIrr = vec3(0.0);
    if (HybridForwardDynPos.w > 0.1 && HybridForwardDynCol.w > 0.001) {
        vec3 _toD = HybridForwardDynPos.xyz - _camRel;
        float _d2 = dot(_toD, _toD);
        float _r2 = HybridForwardDynPos.w * HybridForwardDynPos.w;
        if (_d2 < _r2) {
            float _rt2 = _d2 / max(_r2, 1e-4);
            float _win = max(0.0, 1.0 - _rt2 * _rt2);
            float _att = (_win * _win) / (_d2 + 0.35);
            _dynIrr = HybridForwardDynCol.rgb * (HybridForwardDynCol.w * _att * 0.70);
        }
    }
    _hdr = _albedoLin * (_sunIrr + _ambIrr + _blkIrr + _dynIrr);
#else
#if defined(HYBRID_IS_ITEM_ENTITY) && defined(HYBRID_HAS_RAW_COLOR) && defined(HYBRID_HAS_SAMPLER0)
    // F-19: ExperienceOrbRenderer submits via item_entity_translucent_cull using standalone
    // textures/entity/experience_orb.png (square <= 256x256, never the >= 512px block/item atlas),
    // exact vertex color (r, 255, b<=51, alpha=128/255), and blockLight >= 7/15.
    // Checking texture dimensions + exact alpha/green/blue bounds prevents modded green
    // translucent dropped items from falsely triggering 2.8x HDR glow.
    ivec2 _orbTexSize = textureSize(Sampler0, 0);
    bool _isXpOrb = (_orbTexSize.x == _orbTexSize.y && _orbTexSize.x <= 256
            && abs(_hybridRawColor.a - (128.0 / 255.0)) < 0.015
            && _hybridRawColor.g > 0.992 && _hybridRawColor.b <= 0.21
            && _blockLight >= 0.43);
#else
    bool _isXpOrb = false;
#endif
    if (_isXpOrb) {
        _hdr = _albedoLin * (_HYBRID_EMISSIVE_RADIANCE_SCALE * 1.1);
        _outAlpha = clamp(_outAlpha * 1.55, 0.0, 0.95);
    } else {
        vec3 _N;
    #ifdef HYBRID_HAS_VERTEX_NORMAL
        float _vnLen = length(_hybridWorldNormal);
        if (_vnLen > 1e-4) {
            _N = _hybridWorldNormal / _vnLen;
            if (!gl_FrontFacing) {
                _N = -_N;
            }
        } else {
            vec3 _dN = cross(_dpdx, _dpdy);
            float _dnLen = length(_dN);
            _N = _dnLen > 1e-10 ? (_dN / _dnLen) : vec3(0.0, 1.0, 0.0);
        }
    #else
        vec3 _dN = cross(_dpdx, _dpdy);
        float _dnLen = length(_dN);
        _N = _dnLen > 1e-10 ? (_dN / _dnLen) : vec3(0.0, 1.0, 0.0);
    #endif
        float _camDist = length(_camRel);
        vec3 _V = (_camDist > 1e-4) ? (-_camRel / _camDist) : vec3(0.0, 0.0, 1.0);
        if (dot(_N, _V) < 0.0) {
            _N = -_N;
        }
        float _NdotV = max(dot(_N, _V), 1e-4);

        vec3 _sunDir = (length(HybridForwardSunDir.xyz) > 1e-4)
                ? normalize(HybridForwardSunDir.xyz) : vec3(0.0, 1.0, 0.0);
        float _sunGate = (_dimMode == 0) ? smoothstep(0.15, 0.85, _skyLight) : 0.0;
        float _skyGate = (_dimMode == 0) ? smoothstep(0.05, 0.90, _skyLight) : 1.0;

        float _rawNdotL = dot(_N, _sunDir);
        float _sunNdotL = max(_rawNdotL, 0.0);
        vec3 _hSun = _V + _sunDir;
        float _hSunLen = length(_hSun);
        float _sunLdotH = (_hSunLen > 1e-4) ? max(dot(_sunDir, _hSun / _hSunLen), 0.0) : 0.0;
        float _wrapSun = clamp((_rawNdotL + 0.22) / 1.4884, 0.0, 1.0);
        float _burleySun = _hybridFwdBurley(_NdotV, max(_sunNdotL, 0.05), _sunLdotH, 0.72);
        vec3 _sunRad = HybridForwardSunCol.rgb * (HybridForwardSunDir.w * _sunGate);
        vec3 _sunDiff = _sunRad * (_wrapSun * _burleySun);

        float _hemi = mix(0.42, 1.0, _N.y * 0.5 + 0.5);
        float _faceShade = _hemi * mix(0.82, 1.0, abs(_N.x) * 0.5 + max(_N.y, 0.0) * 0.5);
        vec3 _ambIrr = HybridForwardSkyAmb.rgb * (_skyGate * _hemi) + _dimFloor * _hemi;
        vec3 _blkTint = HybridForwardBlockCol.rgb;
        float _blkPow = pow(_blockLight, 2.2);
        vec3 _blkIrr = _blkTint * (_blkPow * 0.55 * _faceShade);

        vec3 _dynDiff = vec3(0.0);
        vec3 _dynSpec = vec3(0.0);
        vec3 _blkSpec = vec3(0.0);
        vec3 _gelSss = vec3(0.0);
        float _rainWet = (_dimMode == 0) ? clamp(HybridForwardSunCol.w, 0.0, 1.0) : 0.0;
        float _wetMask = _rainWet * smoothstep(0.55, 0.92, _skyLight) * smoothstep(-0.15, 0.45, _N.y);

        // Decode per-part metallic trait from HybridPartMetallic bitset + armor traits (matches entity_mrt_template).
        bool _isMetallic = false;
    #ifdef HYBRID_HAS_VERTEX_NORMAL
        if (_hybridPartSlot >= 1u && _hybridPartSlot <= 192u) {
            uint _mBit = _hybridPartSlot - 1u;
            uint _mWord = uint(HybridPartMetallic[_mBit >> 6u][(_mBit >> 4u) & 3u] + 0.5);
            _isMetallic = ((_mWord & (1u << (_mBit & 15u))) != 0u);
        }
    #endif
    #ifdef HYBRID_IS_ARMOR
    #ifdef HYBRID_HAS_RAW_COLOR
        vec3 _armTint = _hybridRawColor.rgb;
    #else
        vec3 _armTint = vec3(1.0);
    #endif
        if (min(_armTint.r, min(_armTint.g, _armTint.b)) >= 0.992) {
            vec3 _armTex = _HYBRID_FRAG_OUT.rgb;
            bool _isDiamondCyan = (_armTex.b > _armTex.r + 0.12 && _armTex.g > _armTex.r + 0.08);
            bool _isTurtleGreen = (_armTex.g > _armTex.r + 0.07 && _armTex.g > _armTex.b + 0.07);
            if (!_isDiamondCyan && !_isTurtleGreen) {
                _isMetallic = true;
            }
        }
    #endif

        float _glossySpec = _isMetallic ? 1.0 : 0.0;
    #if defined(HYBRID_IS_ARMOR) || defined(HYBRID_IS_ITEM_ENTITY)
        _glossySpec = max(_glossySpec, 0.65);
    #endif
        // Dielectric glossy gel optics for semi-transparent layers (e.g. Slime outer gel):
        // clearer straight-through to show the path-traced inner core, richer at grazing rims,
        // with crisp wet-gel GGX highlights and directional forward subsurface scattering.
        bool _isGelLayer = (_outAlpha > 0.05 && _outAlpha < 0.92);
        float _gelF = 0.0;
        if (_isGelLayer) {
            float _fOneMinus = clamp(1.0 - _NdotV, 0.0, 1.0);
            _gelF = 0.04 + 0.96 * (_fOneMinus * _fOneMinus * _fOneMinus * _fOneMinus * _fOneMinus);
            _outAlpha = clamp(_outAlpha * mix(0.58, 1.15, _gelF), 0.15, 0.92);
            _glossySpec = max(_glossySpec, 0.85);
            _isMetallic = false;
        }
        float _metallic = _isMetallic ? 0.78 : 0.0;
        float _specRough = _isGelLayer
                ? 0.14
                : (_isMetallic ? mix(0.26, 0.10, _wetMask) : mix(0.42, 0.14, max(_wetMask, _glossySpec)));
        vec3 _F0 = _isMetallic
                ? mix(vec3(0.04), max(_albedoLin, vec3(0.12)), _metallic)
                : (_isGelLayer ? vec3(0.04) : mix(vec3(0.04), vec3(0.02037), _wetMask));
        float _specStrength = max(_wetMask, _glossySpec);
        vec3 _wetAlb = _albedoLin * mix(1.0, 0.78, _wetMask * (1.0 - max(_metallic, _glossySpec)));
        vec3 _gelSssTint = _wetAlb * (0.65 + 0.35 * _wetAlb);

        bool _hasDynLight = (HybridForwardDynPos.w > 0.1 && HybridForwardDynCol.w > 0.001);
        if (_hasDynLight) {
            vec3 _toD = HybridForwardDynPos.xyz - _camRel;
            float _d2 = dot(_toD, _toD);
            float _r2 = HybridForwardDynPos.w * HybridForwardDynPos.w;
            if (_d2 < _r2) {
                float _rt2 = _d2 / max(_r2, 1e-4);
                float _win = max(0.0, 1.0 - _rt2 * _rt2);
                float _att = (_win * _win) / (_d2 + 0.35);
                vec3 _dl = _toD * inversesqrt(max(_d2, 1e-6));
                float _dNdotL = _isGelLayer
                        ? clamp((dot(_N, _dl) + 0.35) / 1.8225, 0.0, 1.0)
                        : clamp((dot(_N, _dl) + 0.25) / 1.5625, 0.0, 1.0);
                vec3 _dRad = HybridForwardDynCol.rgb * (HybridForwardDynCol.w * _att);
                _dynDiff = _dRad * _dNdotL;
                if (_specStrength > 0.05) {
                    // _dRad is in Lambertian E/PI units; multiply by PI for incident irradiance E into GGX.
                    _dynSpec = (_dRad * 3.14159265) * (_hybridFwdGgx(_N, _V, _dl, _specRough, _F0) * _specStrength);
                }
                if (_isGelLayer) {
                    vec3 _hSssD = normalize(_dl + _N * 0.35);
                    float _vDotHD = clamp(dot(_V, -_hSssD), 0.0, 1.0);
                    _gelSss += _dRad * ((_vDotHD * _vDotHD * _vDotHD) * 0.45 * _gelSssTint);
                }
            }
        }

        // Directional placed block-light & view-dependent forward subsurface scattering on gel layers
        float _gelHasDirLight = _hasDynLight ? 1.0 : 0.0;
        if (_isGelLayer && HybridForwardBlockPos.w > 0.02 && _blkPow > 0.002) {
            vec3 _toB = HybridForwardBlockPos.xyz - _camRel;
            float _bD2 = dot(_toB, _toB);
            float _bDirW = clamp(HybridForwardBlockPos.w * (1.0 - smoothstep(49.0, 256.0, _bD2)), 0.0, 1.0);
            if (_bDirW > 0.01) {
                vec3 _lBlk = _toB * inversesqrt(max(_bD2, 1e-6));
                float _bAtt = clamp(2.4 / (_bD2 + 0.65), 0.0, 2.2);
                vec3 _bRad = _blkTint * (_blkPow * _bAtt * _bDirW);
                float _bWrap = clamp((dot(_N, _lBlk) + 0.35) / 1.8225, 0.0, 1.0);
                vec3 _bDirDiff = _bRad * (_bWrap * 0.72);
                _blkSpec = (_bRad * 3.14159265) * (_hybridFwdGgx(_N, _V, _lBlk, _specRough, _F0) * 0.85);
                vec3 _hSssB = normalize(_lBlk + _N * 0.35);
                float _vDotHB = clamp(dot(_V, -_hSssB), 0.0, 1.0);
                _gelSss += _bRad * ((_vDotHB * _vDotHB * _vDotHB) * 0.45 * _gelSssTint);
                _gelHasDirLight = max(_gelHasDirLight, _bDirW);
                float _gelAmbScale = mix(0.55, 0.16, _gelHasDirLight);
                _blkIrr = _blkTint * (_blkPow * _gelAmbScale * _faceShade) + _bDirDiff;
            }
        } else if (_isGelLayer && _hasDynLight) {
            _blkIrr = _blkTint * (_blkPow * 0.16 * _faceShade);
        }

        // _sunRad is in Lambertian E/PI units; multiply by PI for incident irradiance E into GGX.
        vec3 _sunSpec = (_sunGate > 0.001 && _specStrength > 0.05)
                ? ((_sunRad * 3.14159265) * (_hybridFwdGgx(_N, _V, _sunDir, _specRough, _F0) * _specStrength))
                : vec3(0.0);
        if (_isGelLayer && _sunGate > 0.001) {
            vec3 _hSssS = normalize(_sunDir + _N * 0.35);
            float _vDotHS = clamp(dot(_V, -_hSssS), 0.0, 1.0);
            _gelSss += _sunRad * ((_vDotHS * _vDotHS * _vDotHS) * 0.40 * _gelSssTint);
        }
        vec3 _gelRim = vec3(0.0);
        if (_isGelLayer) {
            float _rimBlkScale = mix(0.45, 0.16, _gelHasDirLight);
            _gelRim = _gelF * (
                    HybridForwardSkyAmb.rgb * (smoothstep(0.05, 0.85, _skyLight) * 1.15)
                    + _blkTint * (pow(_blockLight, 2.0) * _rimBlkScale)
            );
        }
        // Strict energy conservation: kD = (1 - F) * (1 - metallic), plus metallic ambient env reflection.
        vec3 _F_view = _hybridFwdFresnel(_NdotV, _F0);
        vec3 _effF = clamp(_F_view * _specStrength, vec3(0.0), vec3(1.0));
        vec3 _kD = (vec3(1.0) - _effF) * (1.0 - _metallic);
        vec3 _metalEnvSpec = (_metallic > 0.01)
                ? (_F_view * (_ambIrr + _blkIrr * 0.65) * _metallic)
                : vec3(0.0);
        vec3 _specTotal = _sunSpec + _dynSpec + _blkSpec + _gelRim + _metalEnvSpec;
        if (_isGelLayer) {
            // Compensate for SRC_ALPHA blending so outer dielectric reflection isn't dimmed
            // by the gel's center transmission transparency.
            _specTotal /= max(_outAlpha, 0.35);
        }
        _hdr = (_wetAlb * _kD) * (_sunDiff + _ambIrr + _blkIrr + _dynDiff) + _gelSss + _specTotal;

    #if defined(HYBRID_HAS_OVERLAY_COLOR) && !defined(NO_OVERLAY)
        if (overlayColor.a < 0.99) {
            float _ovStr = clamp(1.0 - overlayColor.a, 0.0, 1.0);
            _hdr += _hybridSrgbToLinear(overlayColor.rgb) * (_ovStr * 1.4);
        }
    #endif

        // Gentle aerial perspective haze on distant world translucent entities (zero on close 1st-person hand)
        if (_dimMode == 0 && _camDist > 18.0 && _skyGate > 0.05) {
            float _fogAmt = clamp((1.0 - exp(-(_camDist - 18.0) * 0.0045)) * 0.55 * _skyGate, 0.0, 0.65);
            _hdr = mix(_hdr, HybridForwardSkyAmb.rgb * 1.35, _fogAmt);
        }
    }
#endif

    // Attenuate distant downward-viewed forward entities, particles, and beacons below thick cloud decks
    // when the camera is above clouds (HybridForwardBlockCol.w carries aboveCloudOvercastAtten).
    float _fwdDist = length(_camRel);
    if (_dimMode == 0 && _fwdDist > 24.0) {
        float _aboveCloudAtten = clamp(HybridForwardBlockCol.w, 0.2, 1.0);
        if (_aboveCloudAtten < 0.999) {
            float _downW = 1.0 - smoothstep(-0.15, 0.05, _camRel.y / _fwdDist);
            float _cloudVis = mix(1.0, _aboveCloudAtten, smoothstep(24.0, 96.0, _fwdDist) * _downW);
            _hdr *= _cloudVis;
        }
    }

    if (HybridRenderSize4.x < -1.0) {
        _hdr.r += HybridCamDelta4.x + HybridMovingEntityMeta.x + HybridMovingEntities[0].x
                + HybridPartPrevMats[0].x + HybridPartSelfLit[0].x + HybridPartMetallic[0].x
                + HybridForwardSunDir.x + HybridForwardSunCol.x + HybridForwardSkyAmb.x
                + HybridForwardDynPos.x + HybridForwardDynCol.x
                + HybridForwardBlockCol.x + HybridForwardBlockPos.x;
    }
    // Non-blended opaque forward draws (HYBRID_OPAQUE_ALPHA) write 0.0 to hdrColor.a so they never
    // clobber the FSR3/DLSS reactive mask with 1.0; blended passes keep _outAlpha for SRC_ALPHA RGB blend
    // while GraphicsPipeline preserves hdrColor.a via VK_BLEND_OP_MAX / alpha blending.
#ifdef HYBRID_OPAQUE_ALPHA
    float _finalOutAlpha = 0.0;
#else
    float _finalOutAlpha = clamp(_outAlpha, 0.0, 1.0);
#endif
    _fwdHdrColor = vec4(_hybridSanitizeFwdRgb(_hdr), _finalOutAlpha);
#endif
}
