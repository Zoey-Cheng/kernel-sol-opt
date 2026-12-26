# Operator Target Spec Schema

用于 `sol-calc --spec <file.yaml>` 与 `sol-gate --spec <file.yaml>` 的算子目标单定义：

```yaml
id: b200_fp8_moe_prefill
gpu: b200                    # b200 | gb300 | h100_sxm | h20
category: multi_kernel_serial # single_kernel | multi_kernel_serial | onchip_coupled | comm_hybrid
roof_subtype: tc_moe         # tc_gemm | tc_attn_d128 | tc_attn_d256 | tc_moe | lm_head | fp32_simt
precision: fp8               # bf16 | fp8 | fp32_simt
gate_mode: forward_0ulp      # forward_0ulp | backward_tol
latency_floor_class: multistage # simple | multistage | p2p_tp | p2p_ep
forward_0ulp_constraints:
  - "Fixed K-tile reduction order; no non-deterministic split-K atomics"
  - "Canonical slot-ordered MoE combine"
buckets:
  - name: "M=32768 (prefill)"
    flops: 1.02e15
    bytes_fused: 1.10e9
    bytes_unfused: 1.75e9
    measured_us: 560.0
```
