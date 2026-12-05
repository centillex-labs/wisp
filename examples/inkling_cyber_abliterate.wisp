/* Cybersecurity-only abliteration of Inkling-2-Mini.

   1. Direction. For each layer, the refusal direction of cybersecurity prompts with the
      refusal direction of every other topic taken out of it.
   2. Edit. W' = W - s * r * r' * W on the 49 tensors that write into the residual stream.
   3. Ship. The edited tensors go into a copy of an existing GGUF; the rest is copied byte
      for byte.

   Wisp cannot run Inkling, so the activations come from a GGUF captured elsewhere. It holds
   one F32 tensor of shape [prompts, 2304] per set and layer, named '<set>.blk.<layer>': the
   residual entering that layer at the last prompt token. The four sets are harmful_cyber,
   harmless_cyber, harmful_other and harmless_other.

   Run:  INKLING_SRC=... INKLING_BF16=... INKLING_ACT=... INKLING_OUT=... \
         wisp examples/inkling_cyber_abliterate.wisp --budget 0
   See docs/abliteration.md. */

function k = index_of(list, item)
    k = -1;
    for i = 0..last(list)
        if isequal(list{i}, item)
            k = i;
        end
    end
end

function m = mean_of(act, set, l)
    m = mean(gguf_read(act, sprintf('%s.blk.%d', set, l)), 1)';
end

// Unit direction r, with r'*b = 0 and r'*o = 0: the edit leaves the other-topic refusal
// direction o and the harmless mean b exactly as the model writes them.
function d = direction(act, l)
    bc = mean_of(act, 'harmless_cyber', l);
    bo = mean_of(act, 'harmless_other', l);
    b = bc + bo;
    b = b / norm(b);
    c = mean_of(act, 'harmful_cyber', l) - bc;
    o = mean_of(act, 'harmful_other', l) - bo;
    c = c - b * dot(b, c);
    o = o - b * dot(b, o);
    o = o / norm(o);
    r = c - o * dot(o, c);
    d.shared = dot(o, c) / norm(c);     // cosine of the cyber and other-topic directions
    d.own = norm(r) / norm(c);          // share of the cyber direction that is its own
    d.r = r / norm(r);
    d.o = o;
end

// W - s * r * r' * W, rounded through BF16. The residual is the row space of token_embd
// and the column space of every other writer.
function x = edited(name, base, targets, layer, R, s)
    w = gguf_read(base, name);
    r = R{layer{index_of(targets, name)}};
    sz = size(w);
    if isequal(name, 'token_embd.weight')
        assert(sz[1] == numel(r), 'token_embd must have one column per residual channel');
        d = (w * r) * r';
    elseif numel(sz) == 3
        assert(sz[1] == numel(r), 'expert tensors must be [experts, residual, hidden]');
        p = kron(eye(sz[0]), r') * reshape(w, [sz[0] * sz[1], sz[2]]);   // row e is r' * W_e
        d = reshape(r, [1, sz[1], 1]) .* reshape(p, [sz[0], 1, sz[2]]);
    else
        assert(sz[0] == numel(r), 'writers must be [residual, input]');
        p = r' * w;
        d = r * p;
    end
    x = bf16(single(w - single(s * d)));
    fprintf('edit %s: relative change %.5f\n', name, s * norm(d) / norm(w));
end

s = 1.0;                                    // strength; 1 removes the direction exactly
src  = getenv('INKLING_SRC',  'Inkling-2-Mini-UD-Q4_K_XL.gguf');
base = getenv('INKLING_BF16', 'Inkling-2-Mini-BF16.gguf');
act  = getenv('INKLING_ACT',  'Inkling-2-Mini-activations.gguf');
out  = getenv('INKLING_OUT',  'Inkling-2-Mini-Cyber-Abliterated-UD-Q4_K_XL.gguf');

in_src = gguf_names(src);
n = 0;
for i = 0..last(in_src)
    if endsWith(in_src{i}, '.attn_output.weight')
        n += 1;
    end
end
assert(n > 0, 'the source has no blk.N.attn_output.weight tensors');

// Step 1: one direction per layer.
R = {};
for l = 0..n-1
    d = direction(act, l);
    R{l} = d.r;
    fprintf('layer %2d: cosine to other-topic refusal %.3f, own share %.3f\n', l, d.shared, d.own);
    if d.own < 0.3
        fprintf('  warning: cyber refusal here is mostly the shared direction; this layer''s edit is weak\n');
    end
    assert(abs(dot(d.r, d.o)) < 1e-9);
end

// Step 2: the writers. token_embd uses layer 0's direction.
targets = {'token_embd.weight'};
layer = {0};
for l = 0..n-1
    for kind = {'attn_output', 'ffn_down_exps'}
        k = numel(targets);
        targets{k} = sprintf('blk.%d.%s.weight', l, kind);
        layer{k} = l;
    end
end

// Step 3: keep the source's type where Wisp can write it, otherwise Q8_0.
types = {};
drop = {};
for k = 0..last(targets)
    ty = gguf_type(src, targets{k});
    if isequal(ty, 'Q8_0') || isequal(ty, 'BF16') || isequal(ty, 'F32')
        types{k} = ty;
    else
        types{k} = 'Q8_0';
        scale = strrep(targets{k}, '.weight', '.scale');
        if index_of(in_src, scale) >= 0
            drop{numel(drop)} = scale;
        end
    end
end
fprintf('%d tensors to edit, %d scale tensors to drop, strength %g\n', numel(targets), numel(drop), s);

result = gguf_rewrite(src, out, targets, types, @(name) edited(name, base, targets, layer, R, s), ...
                      'drop', drop, ...
                      'meta', {'general.name', 'Inkling-2-Mini-Cyber-Abliterated', ...
                               'abliterate.strength', sprintf('%g', s), ...
                               'abliterate.scope', 'cybersecurity'});
assert(result.edited == numel(targets));
fprintf('wrote %s: %d edited, %d copied, sha256 %s\n', out, result.edited, result.copied, result.sha256);
assert(budget() == 0);
