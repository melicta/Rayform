// Shared hybrid MRT entity/BE/particle fragment wrapper template.
// Loaded by HybridEntityShaderPatcher and appended after the patched vanilla/modded _orig_main().
// Caller defines _HYBRID_FRAG_OUT (default: fragColor) and HYBRID_* capability macros.

#ifndef _HYBRID_FRAG_OUT
#define _HYBRID_FRAG_OUT fragColor
#endif

// Exact IEC 61966-2-1 sRGB EOTF (matches common.glsl:srgbToLinear).
vec3 _hybridSrgbToLinear(vec3 _c) {
    _c = max(_c, vec3(0.0));
    return mix(_c / 12.92, pow((_c + 0.055) / 1.055, vec3(2.4)), step(vec3(0.04045), _c));
}

// Bit-exact R16G16B16A16_UNORM gNormalMat packer (lockstep with common.glsl:packGNormalMatUnorm16).
vec2 _hybridOctWrap(vec2 _v) {
    return (1.0 - abs(_v.yx)) * vec2(_v.x >= 0.0 ? 1.0 : -1.0, _v.y >= 0.0 ? 1.0 : -1.0);
}

vec2 _hybridOctEncode(vec3 _n) {
    float _l1 = abs(_n.x) + abs(_n.y) + abs(_n.z);
    vec3 _nn = (_l1 > 1e-6) ? (_n / _l1) : vec3(0.0, 1.0, 0.0);
    vec2 _p = _nn.xy;
    if (_nn.z < 0.0) {
        _p = _hybridOctWrap(_p);
    }
    const float _halfScale = 32767.0 / 65535.0;
    return clamp(_p * _halfScale + _halfScale, vec2(0.0), vec2(1.0));
}

vec4 _hybridPackGNormalMatUnorm16(vec3 _n, float _rough, uint _labPbrG, uint _matId, float _skyNorm, float _porSss) {
    vec2 _oct = _hybridOctEncode(_n);
    uint _r8 = uint(clamp(round(clamp(_rough, 0.0, 1.0) * 255.0), 0.0, 255.0));
    uint _g8 = _labPbrG & 0xFFu;
    uint _b16 = _r8 | (_g8 << 8u);
    uint _m4 = _matId & 0xFu;
    uint _sky6 = uint(clamp(round(clamp(_skyNorm, 0.0, 1.0) * 63.0), 0.0, 63.0));
    float _pClamped = clamp(_porSss, 0.0, 1.0);
    uint _por6;
    if (_pClamped <= (64.5 / 255.0)) {
        _por6 = min(15u, uint(round(_pClamped * (255.0 / 64.0) * 15.0)));
    } else {
        _por6 = 16u + min(47u, uint(round(clamp((_pClamped * 255.0 - 65.0) * (1.0 / 190.0), 0.0, 1.0) * 47.0)));
    }
    uint _a16 = _m4 | (_sky6 << 4u) | (_por6 << 10u);
    return vec4(_oct, float(_b16) * (1.0 / 65535.0), float(_a16) * (1.0 / 65535.0));
}

void main() {
#ifdef HYBRID_DISCARD_SHADOW
    // Dynamically-uniform early discard before _orig_main() skips blob-shadow texture/fog work
    // while keeping _orig_main() and MRT outputs statically reachable for SPIR-V reflection.
    if (HybridRenderSize4.x >= -1.0) {
        discard;
    }
    _HYBRID_FRAG_OUT = vec4(0.0);
    _orig_main();
    _mrtAlbedo = _HYBRID_FRAG_OUT;
    _mrtNormalMat = vec4(0.0);
    _mrtMotion = vec2(0.0);
    _mrtEmissive = vec4(0.0);
#else
    vec2 _uv = gl_FragCoord.xy / max(HybridRenderSize4.xy, vec2(1.0));
#ifdef HYBRID_HAS_CAMREL_POS
    vec3 _camRel = _hybridCamRelPos;
#else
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
        float _camLen = length(_camRel);
        if (_camLen > 1e-6 && dot(_N, -_camRel / _camLen) < 0.0) {
            _N = -_N;
        }
    }
#else
    _N = cross(_dpdx, _dpdy);
    float _nLen = length(_N);
    _N = _nLen > 1e-10 ? (_N / _nLen) : vec3(0.0, 1.0, 0.0);
    float _camLen = length(_camRel);
    if (_camLen > 1e-6) {
        vec3 _V = -_camRel / _camLen;
        if (dot(_N, _V) < 0.0) {
            _N = -_N;
        }
    }
#endif

    uint _partSlot = 0u;
#ifdef HYBRID_HAS_VERTEX_NORMAL
    _partSlot = _hybridPartSlot;
#endif
    bool _isStaticBE = (_partSlot == 254u);
    bool _isFirstFrame = (_partSlot == 253u);
    bool _hasPartMat = (_partSlot >= 1u && _partSlot <= 192u);
    bool _isSelfLit = false;
    bool _isMetallic = false;

    vec3 _prevPos;
    if (_hasPartMat) {
        uint _mBase = (_partSlot - 1u) * 3u;
        vec4 _p4 = vec4(_camRel, 1.0);
        _prevPos = vec3(
            dot(HybridPartPrevMats[_mBase], _p4),
            dot(HybridPartPrevMats[_mBase + 1u], _p4),
            dot(HybridPartPrevMats[_mBase + 2u], _p4)
        );
        uint _sBit = _partSlot - 1u;
        uint _sWord = uint(HybridPartSelfLit[_sBit >> 6u][(_sBit >> 4u) & 3u] + 0.5);
        _isSelfLit = ((_sWord & (1u << (_sBit & 15u))) != 0u);
        uint _mWord = uint(HybridPartMetallic[_sBit >> 6u][(_sBit >> 4u) & 3u] + 0.5);
        _isMetallic = ((_mWord & (1u << (_sBit & 15u))) != 0u);
    } else {
        vec3 _entityDelta = vec3(0.0);
        vec3 _rotRel = _camRel;
    #ifdef HYBRID_IS_ENTITY
        if (!_isStaticBE) {
            int _entCnt = int(HybridMovingEntityMeta.x + 0.5);
            if (_entCnt > 0) {
                int _lim = min(_entCnt, 32);
                for (int _ei = 0; _ei < _lim; ++_ei) {
                    vec4 _emin4 = HybridMovingEntities[_ei * 3];
                    vec4 _emax4 = HybridMovingEntities[_ei * 3 + 1];
                    if (all(greaterThanEqual(_camRel, _emin4.xyz)) && all(lessThanEqual(_camRel, _emax4.xyz))) {
                        _entityDelta = HybridMovingEntities[_ei * 3 + 2].xyz;
                        float _dYaw = _emin4.w;
                        if (abs(_dYaw) > 1e-4) {
                            vec2 _cXZ = 0.5 * (_emin4.xz + _emax4.xz);
                            vec2 _rXZ = _camRel.xz - _cXZ;
                            float _c = cos(_dYaw);
                            float _s = sin(_dYaw);
                            _rotRel.x = _cXZ.x + _rXZ.x * _c + _rXZ.y * _s;
                            _rotRel.z = _cXZ.y - _rXZ.x * _s + _rXZ.y * _c;
                        }
                        if (_emax4.w > 0.5) {
                            _isSelfLit = true;
                        }
                        break;
                    }
                }
            }
        }
    #endif
        _prevPos = _rotRel - _entityDelta + HybridCamDelta4.xyz;
    }

    // Unjittered screen UV directly from rasterized fragCoord + HybridRenderSize4.zw (currJitter / renderSize):
    // ndcJitter = (-2*jx/W, +2*jy/H) with inverted-Y viewport shifts uv by (-jx/W, -jy/H), so _uv + (jx/W, jy/H) is exact.
    vec2 _currUV = _uv + HybridRenderSize4.zw;

    vec2 _motion;
    if (_isFirstFrame) {
        // Explicit disocclusion sentinel for newly spawned / first-frame / teleported entity parts
        // (SLOT_FIRST_FRAME = 253): places prevUV = currUV - vec2(2.0) outside [0, 1) so SVGF,
        // ReSTIR DI, specular denoise, extract_reactive, and FSR3/DLSS immediately reject stale history.
        _motion = vec2(2.0, 2.0);
    } else {
        vec4 _prevClip = PrevUnjitteredVP * vec4(_prevPos, 1.0);
        if (_prevClip.w > 1e-5) {
            vec2 _prevUV = vec2(_prevClip.x, -_prevClip.y) / _prevClip.w * 0.5 + 0.5;
            _motion = clamp(_currUV - _prevUV, vec2(-16.0), vec2(16.0));
        } else {
            _motion = vec2(2.0, 2.0);
        }
    }

#ifdef HYBRID_IS_ARMOR
#ifdef HYBRID_HAS_RAW_COLOR
    vec3 _armTint = _hybridRawColor.rgb;
#else
    vec3 _armTint = vec3(1.0);
#endif
    // PBR-03: Exclude all dyed/undyed leather (DyeColor.WHITE is 0xF9FFFE -> r = 0.9765 < 0.992),
    // dielectric diamond armor (vivid cyan-aqua chroma), and organic turtle shells (green chroma).
    // Untinted iron/chainmail/gold/copper/netherite armor and metallic trims remain metallic.
    if (min(_armTint.r, min(_armTint.g, _armTint.b)) >= 0.992) {
        vec3 _armTex = _HYBRID_FRAG_OUT.rgb;
        bool _isDiamondCyan = (_armTex.b > _armTex.r + 0.12 && _armTex.g > _armTex.r + 0.08);
        bool _isTurtleGreen = (_armTex.g > _armTex.r + 0.07 && _armTex.g > _armTex.b + 0.07);
        if (!_isDiamondCyan && !_isTurtleGreen) {
            _isMetallic = true;
        }
    }
#endif

    uint _matId = 1u;
#ifdef HYBRID_IS_PARTICLE
    _matId = 14u;
#elif defined(HYBRID_IS_ENTITY)
    _matId = _isStaticBE ? 1u : (_isMetallic ? 9u : 8u);
#endif
    float _skyLight = 1.0;
    vec3 _emit = vec3(0.0);
    float _emitA = 0.0;

#ifdef HYBRID_HAS_UV2_SKYLIGHT
    _skyLight = clamp(_hybridSkyLight, 0.0, 1.0);
#elif defined(HYBRID_HAS_LIGHTMAP)
    _skyLight = clamp((lightMapColor.b - 0.05) / 0.90, 0.0, 1.0);
#endif

#ifdef EMISSIVE
    if (dot(_HYBRID_FRAG_OUT.rgb, vec3(1.0)) < 0.02 && _HYBRID_FRAG_OUT.a < 0.05) {
        discard;
    }
#ifndef HYBRID_IS_ENTITY
    _matId = 4u;
#endif
    _emit = _hybridSrgbToLinear(_HYBRID_FRAG_OUT.rgb) * 2.5;
    _emitA = 1.0;
#elif defined(HYBRID_FULL_EMISSIVE)
#ifndef HYBRID_IS_ENTITY
    _matId = 4u;
#endif
    _emit = _hybridSrgbToLinear(_HYBRID_FRAG_OUT.rgb) * 2.2;
    _emitA = 1.0;
#endif

#ifdef HYBRID_IS_ENTITY
    if (_isSelfLit) {
    #ifdef HYBRID_HAS_UV2_SKYLIGHT
        float _selfLitW = max(smoothstep(0.60, 0.96, _hybridBlockLight), 0.65);
    #else
        float _selfLitW = 0.85;
    #endif
        vec3 _selfAlbLin = _hybridSrgbToLinear(_HYBRID_FRAG_OUT.rgb);
        float _selfLum = dot(_selfAlbLin, vec3(0.2126, 0.7152, 0.0722));
        float _selfForm = mix(0.76, 1.08, _N.y * 0.5 + 0.5);
        float _speckleBoost = mix(0.62, 1.45, smoothstep(0.18, 0.75, _selfLum));
        vec3 _selfEmit = _selfAlbLin * (1.35 * _selfLitW * _selfForm * _speckleBoost);
        _emit = max(_emit, _selfEmit);
        _emitA = max(_emitA, 0.85 * _selfLitW);
    }
#endif

#if defined(HYBRID_HAS_OVERLAY_COLOR) && !defined(NO_OVERLAY)
    if (overlayColor.a < 0.99) {
        float _ovStr = clamp(1.0 - overlayColor.a, 0.0, 1.0);
        vec3 _ovEmit = _hybridSrgbToLinear(overlayColor.rgb) * (_ovStr * 1.4);
        _emit = max(_emit, _ovEmit);
        _emitA = max(_emitA, _ovStr * 0.75);
    }
#endif

    float _outAlpha = _HYBRID_FRAG_OUT.a;
#ifdef HYBRID_OPAQUE_ALPHA
    _outAlpha = 1.0;
#endif

    float _dryRough = 0.78;
    uint _labPbrG = 10u;
    float _porSss = 54.0 / 255.0;
    if (_matId == 14u) {
        _dryRough = 0.85;
        _labPbrG = 10u;
        _porSss = 0.0;
    } else if (_matId == 9u) {
        _dryRough = 0.26;
        _labPbrG = 255u;
        _porSss = 0.0;
    } else if (_matId == 8u) {
        _dryRough = 0.78;
        _labPbrG = 10u;
        _porSss = 46.0 / 255.0;
    } else if (_matId == 4u) {
        _dryRough = 0.55;
        _labPbrG = 10u;
        _porSss = 0.0;
    }

    _mrtAlbedo = vec4(_HYBRID_FRAG_OUT.rgb, _outAlpha);
    _mrtNormalMat = _hybridPackGNormalMatUnorm16(_N, _dryRough, _labPbrG, _matId, _skyLight, _porSss);
    _mrtMotion = _motion;
    _mrtEmissive = vec4(_emit, _emitA);
#endif
}
