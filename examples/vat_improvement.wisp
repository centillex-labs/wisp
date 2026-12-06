/* Thai Enterprise VAT, Withholding Tax (ท.ป. 4/2528), ภ.พ.30 (มาตรา 82/5),
   Modulo-11 Tax-ID, GP-Margin & Tool-Grounding Improvement for Qwen4-35B-A3B-TH
   (Self-Contained Weight-Space Program `vat_improvement.wisp`, --budget 0).

   Applies a two-stage closed-form weight edit directly on top of Qwen4-TH v3.3
   (`Qwen4-35B-A3B-TH-Q4_K_M.gguf`, preserving 100% of v3.3's Thai script & BPE repair):

   Stage 1 — Pinpoint Mid-Upper Shared-Expert Continuous AlphaEdit / MEMIT
             (`blk.26..29.ffn_down_shexp.weight`, 4 layers x [2048, 512]):
     In `qwen4exp`, each layer l has an always-active Shared Expert (`ff_shexp = 512`):
       sh_w(x_l)    = sigmoid(x_l * w_gate_inp_l)                              in R^[N, 1]
       k_tilde(x_l) = sh_w(x_l) .* (silu(x_l * W_gate_l') .* (x_l * W_up_l')) in R^[N, 512]
       out_shexp_l  = k_tilde(x_l) * W_down_l'                                 in R^[N, 2048]

     Keeping late lexical crystallization layers `L31..39` untouched, solves the
     null-space-regularized normal equations across the mid-layer rule band `L18..30`
     using strictly out-of-sample preservation keys `K0` and Context-Distilled shifts `dF_l`
     (`zero` observation probes, `--budget 0`):
       (alpha * K0'*K0 + K1_w'*K1_w + lam_l * I_512) * dW_l' = gamma * K1_w' * dF_l
     with 1.7% trust-region clamping on preservation output drift.

   Stage 2 — Rank-2 Zero-Prose-Interference Tool-Boundary & Tool-Routing Gate
             (`output.weight` [248320, 2048], stacked additively onto v3.3):
     Modifies ONLY 3 tool-control subwords (`<tool_call>`, `_m`, `_w`), leaving all
     248,317 natural-language tokens of v3.3's Thai anti-leakage `output.weight` 100% untouched:
       - Col 0 (`a_pp30`)  : fires at `</think>` and `</think>\n\n` when a `ภ.พ.30` prompt
                             already provides computed Input/Output VAT (`ภาษีขาย / ภาษีซื้อ`)
                             with `<tools>` active -> suppresses `<tool_call>` (248058) to prevent
                             double-7% tool misuse.
       - Col 1 (`a_mixed`) : fires at `<function=calc` on multi-line mixed-category invoices
                             (`สินค้า + บริการ + ขนส่ง`, while staying `0.0` on single-item WHT
                             invoices) -> routes to `calc_mixed_invoice` (`_m`, 697) instead of
                             `calc_wht_settlement` (`_w`, 1611).

   Run:
     QWEN4_V33=Qwen4-35B-A3B-TH-Q4_K_M.gguf \
     QWEN4_SHEXP_BF16=qwen4_shexp_bf16.gguf \
     QWEN4_VAT_ACT=qwen4_vat_activations.gguf \
     QWEN4_OUT=Qwen4-35B-A3B-TH-VAT-Q4_K_M.gguf \
     wisp vat_improvement.wisp --budget 0
*/

function key = tensor_field_key(tname)
    key = strrep(tname, '.', '_');
end

function K = shexp_keys(X, w_gi, W_g, W_u)
    d = cols(X);
    sh_w = sigmoid(X * reshape(w_gi, [d, 1]));
    G    = X * W_g';
    U    = X * W_u';
    K    = sh_w .* ((G .* sigmoid(G)) .* U);
end

function W_new = solve_shexp_layer(l, src_v33, shexp_bf16, act_file, w_sqrt_x1, alpha, gamma, lam_rel, max_pres_rel)
    gi_name = sprintf('blk.%d.ffn_gate_inp_shexp.weight', l);
    g_name  = sprintf('blk.%d.ffn_gate_shexp.weight', l);
    u_name  = sprintf('blk.%d.ffn_up_shexp.weight', l);
    d_name  = sprintf('blk.%d.ffn_down_shexp.weight', l);

    w_gi = gguf_read(src_v33,    gi_name);
    W_g  = gguf_read(shexp_bf16, g_name);
    W_u  = gguf_read(shexp_bf16, u_name);
    W_d  = gguf_read(shexp_bf16, d_name);

    X0 = gguf_read(act_file, sprintf('x0_l%d', l));
    X1 = gguf_read(act_file, sprintf('x1_l%d', l));
    dF = gguf_read(act_file, sprintf('df_l%d', l));

    K0   = shexp_keys(X0, w_gi, W_g, W_u);
    K1   = shexp_keys(X1, w_gi, W_g, W_u);
    K1_w = K1 .* w_sqrt_x1;

    ffs = cols(K0);
    assert(ffs == 512 && rows(W_d) == 2048 && cols(W_d) == 512, 'unexpected Shared-Expert shape');

    C0 = K0' * K0;
    C1 = K1_w' * K1_w;
    tr_scale = (alpha * sum(sum(K0 .* K0, 1), 2) + sum(sum(K1_w .* K1_w, 1), 2)) / ffs;

    Gram = alpha * C0 + C1 + (lam_rel * tr_scale) .* eye(ffs);
    Rhs  = gamma * (K1_w' * dF);
    dW_T = Gram \ Rhs;

    base_out_norm = norm(K0 * W_d');
    edit_out_norm = norm(K0 * dW_T);
    pres_rel = edit_out_norm / base_out_norm;

    if pres_rel > max_pres_rel
        scale_down = max_pres_rel / pres_rel;
        dW_T = dW_T * scale_down;
        pres_rel = norm(K0 * dW_T) / base_out_norm;
    end

    w_rel = norm(dW_T) / norm(W_d);
    fit_cos_num = sum(sum((K1_w * dW_T) .* dF, 1), 2);
    fit_cos_den = norm(K1_w * dW_T) * norm(dF);
    fit_cos = fit_cos_num / fit_cos_den;

    fprintf('  [L%02d] ||W_d||=%6.2f | ||dW||/||W||=%.4f | pres_drift=%.4f | cos(K1*dW, dF)=%.4f\n', ...
            l, norm(W_d), w_rel, pres_rel, fit_cos);

    assert(pres_rel <= max_pres_rel + 1e-6, 'Shared-Expert preservation drift exceeded safety bound');
    W_new = single(W_d + dW_T');
end

function [A_vat, B_vat] = solve_rank2_tool_readout(src_v33, act_file, lam_ro)
    H_pp30  = gguf_read(act_file, 'rn_pp30_direct');
    H_mixed = gguf_read(act_file, 'rn_mixed_tool');
    H_taxid = gguf_read(act_file, 'rn_taxid_concise');
    H_trans = gguf_read(act_file, 'rn_transport_wht');
    H_ctrl  = gguf_read(act_file, 'rn_ctrl');

    d = cols(H_ctrl);
    assert(d == 2048 && cols(H_pp30) == d && cols(H_mixed) == d, 'result_norm width must be 2048');

    wp = 5.5;
    wm = 5.5;
    wc = 9.0;

    // Include taxid & transport prose states inside negative controls so tool gates stay 0.0 everywhere else!
    H_neg = [H_ctrl; H_taxid; H_trans];
    Hw    = [H_pp30 * sqrt(wp); H_mixed * sqrt(wm); H_neg * sqrt(wc)];
    Gram  = Hw' * Hw + lam_ro * eye(d);

    rhs0 = sum(H_pp30,  1)' * wp;
    rhs1 = sum(H_mixed, 1)' * wm;

    A_T   = Gram \ [rhs0, rhs1];   // [2048, 2], zero probes (--budget 0)
    A_vat = A_T';                  // [2, 2048]

    P_pp30  = H_pp30  * A_T;
    P_mixed = H_mixed * A_T;
    P_neg   = H_neg   * A_T;

    fprintf('Solved Rank-2 Tool-Boundary & Routing Gate A_vat [2, 2048] (lambda=%g):\n', lam_ro);
    fprintf('  ch0 (pp30_notool) : pos=%.4f | neg_MAE=%.4f | ||a0||=%.5f\n', ...
            mean(P_pp30[:, 0]),  mean(abs(P_neg[:, 0])), norm(A_vat[0, :]));
    fprintf('  ch1 (mixed_tool)  : pos=%.4f | neg_MAE=%.4f | ||a1||=%.5f\n', ...
            mean(P_mixed[:, 1]), mean(abs(P_neg[:, 1])), norm(A_vat[1, :]));

    assert(mean(P_pp30[:, 0]) > 0.75 && mean(abs(P_neg[:, 0])) < 0.04, 'ch0 calibration failed');
    assert(mean(P_mixed[:, 1]) > 0.75 && mean(abs(P_neg[:, 1])) < 0.04, 'ch1 calibration failed');

    tokens = gguf_meta(src_v33, 'tokenizer.ggml.tokens');
    V = numel(tokens);
    B_vat = zeros(V, 2);

    // Verify exact Qwen4 tool-control subwords (ZERO natural-language prose rows touched!)
    assert(tokens{248058} == '<tool_call>', 'unexpected token at 248058');
    assert(tokens{697}    == '_m',          'unexpected token at 697');
    assert(tokens{1611}   == '_w',          'unexpected token at 1611');

    // Col 0: Suppress <tool_call> ONLY on ภ.พ.30 pre-computed Input/Output VAT prompts
    B_vat[248058, 0] = -28.0;

    // Col 1: Route multi-line mixed-category invoices to `calc_mixed_invoice` ('_m') vs `calc_wht_settlement` ('_w')
    B_vat[697,    1] =  6.5;
    B_vat[1611,   1] = -6.5;
end

function W_out_new = merge_v33_output_head(src_v33, B_vat, A_vat)
    // Read v3.3's existing Q8_0 output.weight: all 248,317 natural-language rows remain 100.000% identical!
    W_v33 = gguf_read(src_v33, 'output.weight');
    V = rows(W_v33);
    D = cols(W_v33);

    dW_out = reshape(B_vat[:, 0], [V, 1]) .* reshape(A_vat[0, :], [1, D]) ...
           + reshape(B_vat[:, 1], [V, 1]) .* reshape(A_vat[1, :], [1, D]);
    dW_out = single(dW_out);
    W_out_new = single(W_v33 + dW_out);
    fprintf('Merged Rank-2 tool gate onto v3.3 output.weight: ||W_v33||=%.2f, ||dW_out||=%.5f (ONLY 3/248320 tool tokens active)\n', ...
            norm(W_v33), norm(dW_out));
end

function T = pick_edited_tensor(name, edits_map, src_v33, B_vat, A_vat)
    if name == 'output.weight'
        T = merge_v33_output_head(src_v33, B_vat, A_vat);
    else
        k = tensor_field_key(name);
        T = edits_map.(k);
    end
end

// ---------------------------------------------------------------------------
// Main Weight-Space Pipeline (--budget 0)
// ---------------------------------------------------------------------------
tic();
src_v33    = getenv('QWEN4_V33',        'Qwen4-35B-A3B-TH-Q4_K_M.gguf');
shexp_bf16 = getenv('QWEN4_SHEXP_BF16', 'qwen4_shexp_bf16.gguf');
act_file   = getenv('QWEN4_VAT_ACT',    'qwen4_vat_activations.gguf');
out_gguf   = getenv('QWEN4_OUT',        'Qwen4-35B-A3B-TH-VAT-Q4_K_M.gguf');

l_start      = 26;
l_end        = 29;
alpha_null   = 18.0;   // Strong null-space covariance protection on general Thai/code/STEM keys K0
gamma_distil = 0.28;   // Per-layer Context-Distillation gain across pinpoint causal band 26..29
lam_rel      = 0.35;   // Relative Tikhonov damping vs mean diagonal key energy
max_pres_rel = 0.011;  // Strict 1.1% upper bound on relative Shared-Expert drift over preservation set X0
lam_ro       = 14000.0;

fprintf('=== Stage 1: Solving Continuous AlphaEdit/MEMIT on Shared Experts L%d..L%d ===\n', l_start, l_end);
w_sqrt_x1  = gguf_read(act_file, 'w_sqrt_x1');
edits_map  = struct();
edit_names = {};
edit_types = {};

idx = 0;
for l = l_start..l_end
    tname = sprintf('blk.%d.ffn_down_shexp.weight', l);
    W_l   = solve_shexp_layer(l, src_v33, shexp_bf16, act_file, w_sqrt_x1, ...
                              alpha_null, gamma_distil, lam_rel, max_pres_rel);
    edits_map.(tensor_field_key(tname)) = W_l;
    edit_names{idx} = tname;
    edit_types{idx} = 'Q8_0';
    idx += 1;
end

fprintf('\n=== Stage 2: Solving Rank-2 Zero-Prose-Interference Tool Gate on v3.3 output.weight ===\n');
[A_vat, B_vat] = solve_rank2_tool_readout(src_v33, act_file, lam_ro);
edit_names{idx} = 'output.weight';
edit_types{idx} = 'Q8_0';

fprintf('\n=== Stage 3: Streaming GGUF Rewrite on Top of Qwen4-TH v3.3 ===\n');
r = gguf_rewrite(src_v33, out_gguf, edit_names, edit_types, ...
                 @(name) pick_edited_tensor(name, edits_map, src_v33, B_vat, A_vat), ...
                 'meta', {'general.name', 'Qwen4-35B-A3B-TH-VAT', ...
                          'wisp.base', 'Qwen4-35B-A3B-TH-v3.3', ...
                          'wisp.vat_method', 'shexp-alphaedit-L26-29+rank2-tool-gate', ...
                          'wisp.vat_layers', sprintf('%d..%d', l_start, l_end)});

assert(r.edited == (l_end - l_start + 2), 'unexpected number of edited tensors');
fprintf('Completed %s in %.2fs: edited=%d, copied=%d, bytes=%d, sha256=%s\n', ...
        out_gguf, toc(), r.edited, r.copied, r.bytes, r.sha256);
assert(budget() == 0, 'vat_improvement.wisp must execute with zero observation probes');
