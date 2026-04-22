"""
Text Summariser — Combined Backend Server
==========================================
POST /summarise  — pipeline on frankenstein (server.jl logic) or uploaded text (Server_not_bad logic)
GET  /           — serves public/index.html
"""

import Pkg
for pkg in ["HTTP", "JSON3", "JuMP", "HiGHS", "DataFrames", "Sockets"]
    try; Base.eval(Main, :(using $(Symbol(pkg))))
    catch; Pkg.add(pkg); Base.eval(Main, :(using $(Symbol(pkg)))); end
end
using HTTP, JSON3, JuMP, HiGHS, DataFrames, Statistics

const MARKERS_DIR = joinpath(@__DIR__, "markers")
const PUBLIC_DIR  = joinpath(@__DIR__, "public")
const OUTPUT_DIR  = joinpath(@__DIR__, "output")
const TEXTS_DIR   = @__DIR__

# =============================================================================
# SHARED UTILITIES (used by both paths)
# =============================================================================

normalize_whitespace(s) = strip(replace(String(s), r"\s+" => " "))

function tokenize(s, stopwords)
    cleaned = lowercase(replace(String(s), r"[^a-z\s]" => " "))
    String[w for w in split(cleaned) if length(w) > 2 && !(w in stopwords)]
end

function is_header_like(s)
    t = strip(String(s))
    occursin(r"^(chapter|letter|vol\.?|preface|volume)\b"i, t) ||
    occursin(r"^[ivxlcdm]+\b"i, t) || occursin(r"^\d+$", t) || length(t) < 15
end

function tfidf_weights(sentences, stopwords; top_k=25)
    tf = Dict{String,Int}(); df = Dict{String,Int}()
    for s in sentences
        tks = tokenize(s, stopwords); utks = unique(tks)
        for w in tks; tf[w] = get(tf,w,0)+1; end
        for w in utks; df[w] = get(df,w,0)+1; end
    end
    n = max(length(sentences), 1)
    weights = Dict(w => tf[w]*(log((n+1)/(get(df,w,1)+1))+1.0) for w in keys(tf))
    sorted  = sort(collect(weights), by=x->-x[2])
    sorted[1:min(top_k,length(sorted))]
end

function jaccard(a, b)
    as = Set{String}(String(x) for x in a); bs = Set{String}(String(x) for x in b)
    (isempty(as) && isempty(bs)) && return 0.0
    uni = length(union(as,bs)); uni == 0 ? 0.0 : length(intersect(as,bs))/uni
end

function split_into_segments(text, k)
    text_str = String(text)
    matches  = collect(eachmatch(r"(?:^|\n)((?:CHAPTER|LETTER)\s+[IVXLCDM]+\.?)", text_str))
    if length(matches) < 2
        paras = String[normalize_whitespace(p) for p in split(text_str, r"\n\s*\n+") if !isempty(strip(String(p)))]
        return _bucket(paras, k)
    end
    starts = [m.offset for m in matches]; push!(starts, length(text_str)+1)
    chapters = String[normalize_whitespace(text_str[starts[i]:starts[i+1]-1]) for i in 1:length(matches)]
    return _bucket(chapters, k)
end

function _bucket(items, k)
    isempty(items) && return ["" for _ in 1:k]
    total = sum(length.(items)); target = max(1, total / max(k,1))
    buckets = [String[] for _ in 1:k]; seg = 1; running = 0
    for item in items
        if seg < k && running > 0 && running + length(item) > target; seg += 1; running = 0; end
        push!(buckets[seg], item); running += length(item)
    end
    [join(b, "\n\n") for b in buckets]
end

function extract_sentences(seg_text; min_len=45, max_len=340)
    raw = split(String(seg_text), r"(?<=[.!?])\s+")
    String[normalize_whitespace(s) for s in raw
           if min_len <= length(normalize_whitespace(s)) <= max_len &&
              !is_header_like(normalize_whitespace(s))]
end

function save_output(title::String, extracted::Vector{String}, generated::Vector{String})
    mkpath(OUTPUT_DIR)
    safe_title = replace(title, r"[^a-zA-Z0-9_\-]" => "_")
    path = joinpath(OUTPUT_DIR, "$(safe_title)_$(round(Int,time())).txt")
    open(path, "w") do io
        println(io, "Summary: $title"); println(io, "="^60)
        println(io, "\n--- Extracted Sentences ---\n")
        for (i,s) in enumerate(extracted); println(io, "$i. $s"); end
        if !isempty(generated)
            println(io, "\n--- Generated Summary ---\n")
            for (i,s) in enumerate(generated); println(io, "$i. $s"); end
        end
    end
    @info "Output saved to $path"; path
end

# =============================================================================
# ███████╗████████╗███████╗██╗███╗   ██╗    PATH
# =============================================================================
# Frankenstein path: server.jl logic, completely unchanged
# =============================================================================

function fstein_load_markers(marker_path::String)
    isfile(marker_path) || error("Marker file not found: $marker_path")
    raw = JSON3.read(read(marker_path, String))

    to_int_dict(obj) = Dict{Int, Vector{String}}(
        parse(Int, String(k)) => String.(v) for (k, v) in obj
    )

    function safe_weights(obj, default)
        try
            isnothing(obj) && return default
            isempty(obj)   && return default
            ks = Tuple(Symbol.(String.(keys(obj))))
            length(ks) == 0 && return default
            return NamedTuple{ks}(Float64.(values(obj)))
        catch; return default; end
    end

    default_penalty = (dialogue_sprawl=3.0, specificity=4.5, narrative_distance=2.5,
                       subplot=3.5, wrong_segment=15.0, blacklist=15.0,
                       opening_quote=3.5, pronoun_start=0.3, punctuation_end=0.8)
    default_scoring = (local_tfidf=0.6, global_tfidf=0.5, entity_bonus=1.5,
                       plot_score_multiplier=1.8, segment_phase_bonus=1.5,
                       length_bonus_short=-1.5, length_bonus_medium=2.0,
                       length_bonus_long=1.5, length_bonus_very_long=0.8, edge_position=0.4)
    default_opt     = (sentence_part=2.0, coverage_part=0.6, redundancy_part=-3.5, theme_coverage_part=1.5)

    hp = get(raw, :hyperparameters, nothing)
    k_segments = if hp !== nothing && haskey(hp, :k_segments); Int(hp[:k_segments])
                 elseif haskey(raw, :metadata) && haskey(raw[:metadata], :segments); Int(raw[:metadata][:segments])
                 else; 9; end
    top_m                = (hp !== nothing && haskey(hp, :top_m_per_segment))    ? Int(hp[:top_m_per_segment])        : 25
    n_global_terms       = (hp !== nothing && haskey(hp, :n_global_terms))       ? Int(hp[:n_global_terms])           : 15
    redundancy_threshold = (hp !== nothing && haskey(hp, :redundancy_threshold)) ? Float64(hp[:redundancy_threshold]) : 0.50

    ppg = get(raw, :plot_phrase_groups, nothing)
    get_phrases(group, key) = (group === nothing) ? String[] : (haskey(group, key) ? String.(group[key]) : String[])
    creation_phrases = get_phrases(ppg, :creation)
    murder_phrases   = get_phrases(ppg, :murder)
    demand_phrases   = get_phrases(ppg, :demand)
    revenge_phrases  = get_phrases(ppg, :revenge)
    death_of_phrases = get_phrases(ppg, :death_of)
    ending_phrases   = get_phrases(ppg, :ending)

    chars = get(raw, :characters, Dict())
    named_entities  = haskey(chars, :all_named_entities) ? String.(chars[:all_named_entities]) : String[]
    main_plot_chars = haskey(chars, :main_plot)          ? Set(String.(chars[:main_plot]))      : Set{String}()

    return (
        k_segments=k_segments, top_m=top_m, n_global_terms=n_global_terms,
        redundancy_threshold=redundancy_threshold, named_entities=named_entities,
        main_plot_chars=main_plot_chars,
        stopwords=Set(String.(get(raw, :stopwords, []))),
        vague_words=Set(String.(get(raw, :vague_words, []))),
        plot_verbs=Set(String.(get(raw, :plot_verbs, []))),
        subplot_markers=String.(get(raw, :subplot_markers, [])),
        creation_phrases=creation_phrases, murder_phrases=murder_phrases,
        demand_phrases=demand_phrases, revenge_phrases=revenge_phrases,
        death_of_phrases=death_of_phrases, ending_phrases=ending_phrases,
        segment_themes=to_int_dict(get(raw, :segment_themes, Dict())),
        seg_contexts=haskey(raw, :segment_contexts) ? String.(raw[:segment_contexts]) : String[],
        wrong_segment_phrases=to_int_dict(get(raw, :wrong_segment_penalties, Dict())),
        blacklist_phrases=String.(get(raw, :blacklist_phrases, [])),
        penalty_weights=safe_weights(get(raw, :penalty_weights, nothing), default_penalty),
        scoring_weights=safe_weights(get(raw, :scoring_weights, nothing), default_scoring),
        opt_weights=safe_weights(get(raw, :optimization_weights, nothing), default_opt)
    )
end

function fstein_entity_bonus(s, m)
    sl = lowercase(String(s))
    !any(occursin(e,sl) for e in m.named_entities) && return 0.0
    !any(occursin(v,sl) for v in m.plot_verbs)     && return 0.0
    Float64(min(count(e->occursin(e,sl), m.named_entities), 4)) * 1.5
end

function fstein_plot_score(s, m)
    sl = lowercase(String(s))
    creation = sum(occursin(kw,sl) for kw in m.creation_phrases; init=0)
    demand   = sum(occursin(kw,sl) for kw in m.demand_phrases;   init=0)
    revenge  = sum(occursin(kw,sl) for kw in m.revenge_phrases;  init=0)
    death_of = sum(occursin(kw,sl) for kw in m.death_of_phrases; init=0)
    ending   = sum(occursin(kw,sl) for kw in m.ending_phrases;   init=0)
    has_ent  = any(occursin(e,sl) for e in m.named_entities)
    murder   = (has_ent && !isempty(m.murder_phrases)) ? sum(occursin(kw,sl) for kw in m.murder_phrases; init=0) : 0
    4.0*creation + 3.5*murder + 4.0*demand + 2.5*revenge + 5.5*death_of + 3.0*ending
end

function fstein_segment_phase_bonus(s, seg_id, m)
    sl = lowercase(String(s))
    hits = count(w->occursin(w,sl), get(m.segment_themes, seg_id, String[]))
    Float64(min(hits,3)) * 1.5
end

function fstein_specificity_pen(s, m)
    tks = split(lowercase(String(s))); isempty(tks) && return 0.0
    ratio = count(w->w in m.vague_words, tks) / length(tks)
    ratio > 0.28 ? 4.0*(ratio-0.28)/0.72 : 0.0
end

function fstein_narrative_dist_pen(s, seg_id, m)
    seg_id in [4,5,6] || return 0.0
    any(occursin(c,lowercase(String(s))) for c in m.main_plot_chars) ? 0.0 : m.penalty_weights.narrative_distance
end

function fstein_dialogue_sprawl_pen(s, m)
    ss = String(s)
    n  = length(collect(eachmatch(r"\"[^\"]{10,}\"", ss))) +
         length(collect(eachmatch(r"\u201c[^\u201c\u201d]{10,}\u201d", ss)))
    n >= 1 ? m.penalty_weights.dialogue_sprawl : 0.0
end

fstein_opening_quote_pen(s)        = startswith(strip(String(s)), "\u201c") ? 3.5 : 0.0
fstein_wrong_seg_pen(s, seg_id, m) = any(occursin(p,lowercase(String(s))) for p in get(m.wrong_segment_phrases, seg_id, String[])) ? m.penalty_weights.wrong_segment : 0.0
fstein_blacklist_pen(s, m)         = any(occursin(p,lowercase(String(s))) for p in m.blacklist_phrases) ? m.penalty_weights.blacklist : 0.0
function fstein_subplot_pen(s, m)
    hits = count(kw->occursin(kw,lowercase(String(s))), m.subplot_markers)
    hits >= 2 ? Float64(hits)*1.2 : 0.0
end

function fstein_sentence_score(s, seg_terms, global_terms, local_idx, n_local, seg_id, m)
    tks        = tokenize(s, m.stopwords)
    l          = length(String(s))
    length_bon = l < 60 ? -1.5 : l <= 200 ? 2.0 : l <= 320 ? 1.5 : 0.8
    pronoun_pen= occursin(r"^(he|she|it|they|his|her|their|him|them)\b"i, strip(String(s))) ? 0.3 : 0.0
    punct_pen  = occursin(r"[:;]$", strip(String(s))) ? 0.8 : 0.0
    edge_bon   = (local_idx==1 || local_idx==n_local) ? 0.4 : 0.0

    0.6*count(w->w in seg_terms, tks) + 0.5*count(w->w in global_terms, tks) +
    fstein_entity_bonus(s,m) + 1.8*fstein_plot_score(s,m) + fstein_segment_phase_bonus(s,seg_id,m) +
    length_bon + edge_bon -
    4.5*fstein_specificity_pen(s,m) - pronoun_pen - punct_pen -
    3.5*fstein_subplot_pen(s,m) - fstein_narrative_dist_pen(s,seg_id,m) -
    fstein_dialogue_sprawl_pen(s,m) - fstein_opening_quote_pen(s) -
    fstein_wrong_seg_pen(s,seg_id,m) - fstein_blacklist_pen(s,m)
end

function fstein_run_ilp(shortlisted, m, K)
    n = length(shortlisted); n == 0 && return Int[]

    cov_pairs   = tfidf_weights([r.sentence for r in shortlisted], m.stopwords; top_k=m.n_global_terms)
    cov_terms   = [t for (t,_) in cov_pairs]
    cov_weights = begin w=[w for (_,w) in cov_pairs]; isempty(w) ? Float64[] : w./maximum(w) end

    A = zeros(Int, n, length(cov_terms))
    for i in 1:n, t in 1:length(cov_terms)
        A[i,t] = occursin(cov_terms[t], lowercase(shortlisted[i].sentence)) ? 1 : 0
    end

    tok_sets = [Set{String}(tokenize(r.sentence, m.stopwords)) for r in shortlisted]
    pair_i=Int[]; pair_j=Int[]; pair_sim=Float64[]
    for i in 1:n-1, j in i+1:n
        sim = jaccard(tok_sets[i], tok_sets[j])
        sim >= m.redundancy_threshold && (push!(pair_i,i); push!(pair_j,j); push!(pair_sim,sim))
    end

    theme_list_raw = [m.creation_phrases, m.murder_phrases, m.demand_phrases,
                      m.death_of_phrases, m.revenge_phrases, m.ending_phrases]
    theme_list = [pl for pl in theme_list_raw if !isempty(pl)]
    n_themes   = length(theme_list)
    theme_hit  = zeros(Int, n, n_themes)
    for i in 1:n
        sl = lowercase(shortlisted[i].sentence)
        for (k,phrases) in enumerate(theme_list)
            theme_hit[i,k] = any(occursin(p,sl) for p in phrases) ? 1 : 0
        end
    end

    seg_map     = Dict(seg_id => [i for i in 1:n if shortlisted[i].segment==seg_id] for seg_id in 1:K)
    effective_K = min(K, count(sid->!isempty(get(seg_map,sid,Int[])), 1:K))

    mdl = Model(HiGHS.Optimizer); set_silent(mdl)
    @variable(mdl, x[1:n], Bin)
    @variable(mdl, c[1:length(cov_terms)], Bin)
    @variable(mdl, y[1:length(pair_i)], Bin)
    @variable(mdl, z[1:n_themes], Bin)

    for seg_id in 1:K
        idxs = get(seg_map, seg_id, Int[])
        !isempty(idxs) && @constraint(mdl, sum(x[i] for i in idxs) <= 1)
    end
    @constraint(mdl, sum(x[i] for i in 1:n) == effective_K)
    for t in 1:length(cov_terms)
        idxs = [i for i in 1:n if A[i,t]==1]
        isempty(idxs) ? @constraint(mdl, c[t]==0) : @constraint(mdl, c[t] <= sum(x[i] for i in idxs))
    end
    for p in 1:length(pair_i)
        i=pair_i[p]; j=pair_j[p]
        @constraint(mdl, y[p]<=x[i]); @constraint(mdl, y[p]<=x[j]); @constraint(mdl, y[p]>=x[i]+x[j]-1)
    end
    for k in 1:n_themes
        idxs_k = [i for i in 1:n if theme_hit[i,k]==1]
        isempty(idxs_k) ? @constraint(mdl, z[k]==0) : @constraint(mdl, z[k] <= sum(x[i] for i in idxs_k))
    end

    sent_part  = sum(shortlisted[i].score * x[i] for i in 1:n)
    cov_part   = isempty(cov_terms) ? 0.0 : sum(cov_weights[t]*c[t] for t in 1:length(cov_terms))
    red_part   = isempty(pair_i)    ? 0.0 : sum(pair_sim[p]*y[p]    for p in 1:length(pair_i))
    theme_part = n_themes==0        ? 0.0 : sum(z[k] for k in 1:n_themes)

    @objective(mdl, Max, 2.0*sent_part + 0.6*cov_part - 3.5*red_part + 1.5*theme_part)
    optimize!(mdl)
    sort([i for i in 1:n if value(x[i]) > 0.5], by=i->shortlisted[i].segment)
end

function fstein_generate_summary(extracted::Vector{String}, seg_contexts::Vector{String};
    model::String="qwen2.5:3b", ollama_url::String="http://localhost:11434/api/generate")
    contexts      = isempty(seg_contexts) ? ["Segment $i of the text" for i in 1:length(extracted)] :
                    seg_contexts[1:min(length(seg_contexts), length(extracted))]
    context_block = join(["Passage $(i): $(contexts[i])" for i in 1:length(extracted)], "\n")
    numbered      = join(["$(i). $(s)" for (i,s) in enumerate(extracted)], "\n\n")
    system = """
You are a literary summariser. For each numbered passage, write exactly one summary sentence.
Rules:
1. State what HAPPENS — an action or outcome, not a feeling or thought.
2. Fully self-contained — no pronouns as subject. Always use the character's name.
3. Be concrete — name characters and events directly.
4. No dialogue — describe what is said, never quote.
5. One idea per sentence. Keep it compact.
Output ONLY a numbered list. No preamble.
"""
    user = "Background context:\n$(context_block)\n\nPassages:\n$(numbered)\n\nWrite exactly one summary sentence per passage, numbered 1 to $(length(extracted)).\nOutput ONLY the numbered list."
    payload  = Dict("model"=>model, "prompt"=>system*"\n\nUser: "*user, "stream"=>false, "options"=>Dict("temperature"=>0.2,"num_predict"=>600))
    resp     = HTTP.post(ollama_url, ["Content-Type"=>"application/json"], JSON3.write(payload); readtimeout=120)
    raw      = strip(String(JSON3.read(String(resp.body))[:response]))
    generated = String[]
    for line in split(raw, "\n")
        m = match(r"^\d+\.\s+(.+)$", strip(line)); m !== nothing && push!(generated, strip(m.captures[1]))
    end
    generated
end

function fstein_run_pipeline(text::String, markers; K::Int=markers.k_segments)
    segments  = split_into_segments(text, K)
    seg_sents = Dict{Int,Vector{String}}(); all_sents = String[]
    for (i,seg) in enumerate(segments)
        s = extract_sentences(seg)
        isempty(s) && (s = extract_sentences(seg; min_len=20))
        isempty(s) && (s = [normalize_whitespace(seg)[1:min(220,length(normalize_whitespace(seg)))] * "."])
        seg_sents[i] = s; append!(all_sents, s)
    end
    global_terms = Set(first.(tfidf_weights(all_sents, markers.stopwords; top_k=markers.n_global_terms)))
    candidates = NamedTuple[]
    for seg_id in 1:K
        sents     = get(seg_sents, seg_id, String[])
        seg_terms = Set(first.(tfidf_weights(sents, markers.stopwords; top_k=10)))
        n_local   = length(sents)
        for (idx,s) in enumerate(sents)
            sc = fstein_sentence_score(s, seg_terms, global_terms, idx, n_local, seg_id, markers)
            push!(candidates, (segment=seg_id, sentence=s, score=sc, tokens=Set{String}(tokenize(s, markers.stopwords))))
        end
    end
    shortlisted = NamedTuple[]
    for seg_id in 1:K
        pool = sort(filter(r->r.segment==seg_id, candidates), by=r->-r.score)
        append!(shortlisted, pool[1:min(markers.top_m, length(pool))])
    end
    selected_ids = fstein_run_ilp(shortlisted, markers, K)
    extracted    = [shortlisted[i].sentence for i in selected_ids]
    generated    = try fstein_generate_summary(extracted, markers.seg_contexts)
                   catch e; @warn "Summary generation failed: $e"; String[]; end
    (extracted=extracted, generated=generated)
end

# =============================================================================
# UPLOAD PATH
# Taken from Server_not_bad.jl — all logic unchanged
# =============================================================================

function lowercase_vec(xs)
    String[lowercase(normalize_whitespace(String(x))) for x in xs if !isempty(strip(String(x)))]
end

function strvec(obj)
    obj === nothing && return String[]
    try
        return String[normalize_whitespace(String(x)) for x in obj if !isempty(strip(String(x)))]
    catch
        return String[]
    end
end

function unique_preserve(xs::Vector{String})
    seen = Set{String}()
    out  = String[]
    for x in xs
        if !(x in seen)
            push!(out, x)
            push!(seen, x)
        end
    end
    out
end

get_s(obj, key, default="") = try String(get(obj, key, default)); catch; default; end
get_obj(obj, key) = try get(obj, key, nothing); catch; nothing; end

clean_marker_phrase(x::String) = replace(lowercase(normalize_whitespace(x)), r"^[^a-z0-9]+|[^a-z0-9]+$" => "")

function normalize_phrase_list(xs)
    ys = String[]
    for x in strvec(xs)
        y = clean_marker_phrase(x)
        isempty(y) && continue
        push!(ys, y)
    end
    unique_preserve(ys)
end

function normalize_phrase_dict(obj)
    out = Dict{String,Vector{String}}(); obj === nothing && return out
    if obj isa AbstractDict || hasmethod(pairs, (typeof(obj),))
        try
            for (k, v) in pairs(obj)
                vals = normalize_phrase_list(v)
                isempty(vals) && continue
                out[lowercase(normalize_whitespace(String(k)))] = vals
            end
            return out
        catch
        end
    end
    if obj isa AbstractVector
        for item in obj
            try
                label   = lowercase(normalize_whitespace(String(get(item, :label, get(item, "label", "")))))
                phrases = normalize_phrase_list(get(item, :phrases, get(item, "phrases", String[])))
                isempty(label) || isempty(phrases) || (out[label] = phrases)
            catch
            end
        end
    end
    out
end

function upload_to_int_dict(obj)
    obj === nothing && return Dict{Int, Vector{String}}()
    out = Dict{Int, Vector{String}}()
    try
        for (k, v) in pairs(obj)
            idx = try parse(Int, String(k)); catch; continue; end
            out[idx] = normalize_phrase_list(v)
        end
    catch
    end
    out
end

function merge_weights(obj, default::NamedTuple)
    merged = Dict{Symbol, Float64}(pairs(default))
    if obj !== nothing
        try
            for (k, v) in pairs(obj)
                sym = Symbol(String(k))
                if haskey(merged, sym)
                    try merged[sym] = Float64(v); catch; end
                end
            end
        catch
        end
    end
    NamedTuple{Tuple(keys(merged))}(values(merged))
end

function merge_bools(obj, default::NamedTuple)
    merged = Dict{Symbol, Bool}(pairs(default))
    if obj !== nothing
        try
            for (k, v) in pairs(obj)
                sym = Symbol(String(k))
                if haskey(merged, sym)
                    try merged[sym] = Bool(v); catch; end
                end
            end
        catch
        end
    end
    NamedTuple{Tuple(keys(merged))}(values(merged))
end

function normalize_segment_data(raw_seg_data, k_segments)
    out_contexts=Dict{Int,String}(); out_themes=Dict{Int,Vector{String}}()
    out_devs=Dict{Int,Vector{String}}(); out_anti=Dict{Int,Vector{String}}()
    if raw_seg_data !== nothing
        try
            for (k,v) in pairs(raw_seg_data)
                idx = try parse(Int,String(k)); catch; continue; end
                ctx  = normalize_whitespace(get_s(v, :context, get_s(v, "context", "")))
                thm  = normalize_phrase_list(get(v, :themes, get(v, "themes", String[])))
                devs = normalize_phrase_list(get(v, :development_markers, get(v, "development_markers", get(v, :event_phrases, get(v, "event_phrases", String[])))))
                anti = normalize_phrase_list(get(v, :anti_markers, get(v, "anti_markers", String[])))
                !isempty(ctx)  && (out_contexts[idx] = ctx)
                !isempty(thm)  && (out_themes[idx]   = thm)
                !isempty(devs) && (out_devs[idx]     = devs)
                !isempty(anti) && (out_anti[idx]     = anti)
            end
        catch; end
    end
    isempty(out_themes) && begin
        old = upload_to_int_dict(get_obj(raw_seg_data, :segment_themes))
        isempty(old) || merge!(out_themes, old)
    end
    contexts_arr=String[]; themes=Dict{Int,Vector{String}}()
    devs=Dict{Int,Vector{String}}(); anti=Dict{Int,Vector{String}}()
    for i in 1:k_segments
        push!(contexts_arr, get(out_contexts, i, "Segment $i of the text"))
        themes[i]=get(out_themes, i, String[])
        devs[i]  =get(out_devs, i, String[])
        anti[i]  =get(out_anti, i, String[])
    end
    (contexts=contexts_arr, themes=themes, devs=devs, anti=anti)
end

function upload_load_markers_from_raw(raw)
    raw === nothing && error("No marker data provided")

    default_penalty = (dialogue_sprawl=4.5, specificity=4.0, narrative_distance=2.0,
                       secondary_focus=2.5, wrong_segment=12.0, blacklist=15.0,
                       opening_quote=5.0, pronoun_start=2.2, punctuation_end=1.0,
                       anti_marker=2.0, quote_ratio=4.0)
    default_scoring = (local_tfidf=0.7, global_tfidf=0.5, entity_bonus=1.6,
                       development_bonus=2.4, major_dev_bonus=2.0, segment_theme_bonus=1.6,
                       segment_dev_bonus=2.2, outcome_bonus=1.8, edge_position=0.4,
                       length_bonus_short=-2.0, length_bonus_medium=2.0,
                       length_bonus_long=1.2, length_bonus_very_long=0.4)
    default_opt  = (sentence_part=2.0, coverage_part=0.6, redundancy_part=-3.5,
                    development_coverage_part=1.8, segment_theme_part=1.0)
    default_prefs = (prefer_named_subjects=true, prefer_concrete_actions_or_claims=true,
                     prefer_outcomes_or_turning_points=true, avoid_dialogue_heavy_sentences=true,
                     avoid_pronoun_only_openings=true, avoid_minor_reactions=true, avoid_pure_description=true)
    default_stopwords = Set(["the","and","for","that","with","this","from","have","were","which","would","their","there","about","into","upon","been","them","they","then","than","when","what","your","will","shall","could","should","might","must","more","most","very","some","such","each","much","many","only","also","again","still","where","while","whose","being","because","through","these","those","under","over","between","after","before","every","never","always","among","although","however","without","within","off","out","our","his","her","him","she","he","it","its","you","we","us","was","had","has","did","does","but","not","are","all","any","can","may","said","say","who","how","let","yet","nor","my","me","i","a","an","of","to","in","on","at","by","as","or","if","is","be","do","now","just","so","no","up","down","here","too","got","get","well","way"])
    default_vague = Set(["good","bad","great","nice","terrible","fine","better","best","wonderful","amazing","awful","horrible","fantastic","strange","large","small","big","little","beautiful","ugly","happy","sad","angry","scared","normal","perfect","important","interesting","remarkable","significant"])

    hp   = get_obj(raw, :hyperparameters)
    meta = get_obj(raw, :metadata)
    k_segments = begin
        v = nothing
        if hp !== nothing; try v=Int(get(hp,:k_segments,nothing)); catch; end; end
        if v === nothing && meta !== nothing; try v=Int(get(meta,:segments,nothing)); catch; end; end
        v === nothing ? 9 : v
    end
    top_m                = hp !== nothing ? (try Int(get(hp,:top_m_per_segment,12)); catch; 12; end) : 12
    n_global_terms       = hp !== nothing ? (try Int(get(hp,:n_global_terms,15));    catch; 15; end) : 15
    redundancy_threshold = hp !== nothing ? (try Float64(get(hp,:redundancy_threshold,0.50)); catch; 0.50; end) : 0.50

    chars = get_obj(raw, :characters)
    named_entities = chars !== nothing ? normalize_phrase_list(get(chars,:all_named_entities,get(chars,"all_named_entities",String[]))) : String[]
    main_entities  = chars !== nothing ? normalize_phrase_list(get(chars,:main_entities,get(chars,"main_entities",get(chars,:main_plot,get(chars,"main_plot",String[]))))) : String[]

    stopwords = begin xs=normalize_phrase_list(get(raw,:stopwords,get(raw,"stopwords",String[]))); isempty(xs) ? default_stopwords : Set(xs) end
    vague_words = begin xs=normalize_phrase_list(get(raw,:vague_words,get(raw,"vague_words",String[]))); isempty(xs) ? default_vague : Set(xs) end

    dev_markers_global = normalize_phrase_list(get(raw,:development_markers,get(raw,"development_markers",get(raw,:plot_verbs,get(raw,"plot_verbs",String[])))))
    major_dev_groups   = normalize_phrase_dict(get_obj(raw,:major_development_groups))
    isempty(major_dev_groups) && (major_dev_groups = normalize_phrase_dict(get_obj(raw,:plot_phrase_groups)))
    anti_summary_markers   = normalize_phrase_dict(get_obj(raw,:anti_summary_markers))
    secondary_focus_markers= normalize_phrase_list(get(raw,:secondary_focus_markers,get(raw,"secondary_focus_markers",get(raw,:subplot_markers,get(raw,"subplot_markers",String[])))))
    blacklist_phrases      = normalize_phrase_list(get(raw,:blacklist_phrases,get(raw,"blacklist_phrases",String[])))
    wrong_segment_phrases  = upload_to_int_dict(get_obj(raw,:wrong_segment_penalties))

    raw_seg_data = get_obj(raw, :segment_data)
    seginfo = normalize_segment_data(raw_seg_data, k_segments)
    if isempty(seginfo.themes)
        seginfo = (contexts=seginfo.contexts, themes=upload_to_int_dict(get_obj(raw,:segment_themes)),
                   devs=Dict{Int,Vector{String}}(), anti=Dict{Int,Vector{String}}())
    end
    old_contexts = strvec(get(raw,:segment_contexts,get(raw,"segment_contexts",String[])))
    if !isempty(old_contexts)
        patched = copy(seginfo.contexts)
        for i in 1:min(length(old_contexts),length(patched)); patched[i]=old_contexts[i]; end
        seginfo = (contexts=patched, themes=seginfo.themes, devs=seginfo.devs, anti=seginfo.anti)
    end

    return (
        k_segments=k_segments, top_m=top_m, n_global_terms=n_global_terms,
        redundancy_threshold=redundancy_threshold, named_entities=named_entities,
        main_entities=Set(main_entities), stopwords=stopwords, vague_words=vague_words,
        development_markers=Set(dev_markers_global), major_dev_groups=major_dev_groups,
        seg_contexts=seginfo.contexts, segment_themes=seginfo.themes,
        segment_dev_markers=seginfo.devs, segment_anti_markers=seginfo.anti,
        anti_summary_markers=anti_summary_markers, secondary_focus_markers=secondary_focus_markers,
        wrong_segment_phrases=wrong_segment_phrases, blacklist_phrases=blacklist_phrases,
        penalty_weights=merge_weights(get_obj(raw,:penalty_weights), default_penalty),
        scoring_weights=merge_weights(get_obj(raw,:scoring_weights), default_scoring),
        opt_weights=merge_weights(get_obj(raw,:optimization_weights), default_opt),
        summary_preferences=merge_bools(get_obj(raw,:summary_preferences), default_prefs)
    )
end

function ollama_generate_json(prompt::String;
    model::String=get(ENV,"OLLAMA_MODEL","qwen2.5:3b"),
    ollama_url::String=get(ENV,"OLLAMA_URL","http://localhost:11434/api/generate"),
    max_retries::Int=3, num_predict::Int=3000, temperature::Float64=0.1, readtimeout::Int=180)
    last_err = nothing
    for attempt in 1:max_retries
        try
            payload = Dict("model"=>model,"prompt"=>prompt,"stream"=>false,
                           "options"=>Dict("temperature"=>temperature,"num_predict"=>num_predict))
            resp = HTTP.post(ollama_url, ["Content-Type"=>"application/json"], JSON3.write(payload); readtimeout=readtimeout)
            raw  = strip(String(JSON3.read(String(resp.body))[:response]))
            println("\n--- RAW OLLAMA RESPONSE START ---")
            println(raw)
            println("--- RAW OLLAMA RESPONSE END ---\n")

            raw  = replace(raw, r"^```json\s*"m => ""); raw = replace(raw, r"^```\s*"m => ""); raw = replace(raw, r"\s*```$"m => "")
            m = match(r"\{.*\}"s, raw); m === nothing && error("No JSON object found")
            raw = replace(m.match, r",\s*([}\]])" => s"\1")
            return JSON3.read(raw)
        catch e
            last_err = e; @warn "Ollama JSON attempt $attempt/$max_retries failed" exception=e; sleep(2)
        end
    end
    error("Failed to generate valid JSON after $max_retries attempts: $last_err")
end

function safe_slice(s::AbstractString, from::Int, to::Int)
    n = ncodeunits(s); from=max(1,min(from,n)); to=max(from,min(to,n))
    while from<=n && !isvalid(s,from); from+=1; end
    while to>=from && !isvalid(s,to); to-=1; end
    from>to ? "" : s[from:to]
end

function sample_text_for_global_markers(text::String)
    n = ncodeunits(text); n <= 12000 && return text
    join([safe_slice(text,1,3000), safe_slice(text,div(n,4)-1200,div(n,4)+1200),
          safe_slice(text,div(n,2)-1500,div(n,2)+1500), safe_slice(text,div(3n,4)-1200,div(3n,4)+1200),
          safe_slice(text,n-2999,n)], "\n...\n")
end

function generate_global_markers_ollama(text::String, k_segments::Int;
    model::String=get(ENV,"OLLAMA_MODEL","qwen2.5:3b"), ollama_url::String=get(ENV,"OLLAMA_URL","http://localhost:11434/api/generate"))
    sample = sample_text_for_global_markers(text)
    prompt = """
You are generating supervision data for an extractive summarization system.
The schema is fixed across all texts. The values must be specific to THIS text.
Do not invent unsupported content. Be sparse rather than guessing.
Interpret "major developments" broadly:
- fiction: events, revelations, confrontations, decisions
- non-fiction: claims, conceptual shifts, evidence, conclusions

Return ONLY a valid JSON object with this exact structure:
{
  "metadata": { "text": "<title or short identifier>", "segments": $k_segments },
  "characters": {
    "main_entities": ["..."],
    "all_named_entities": ["..."]
  },
  "stopwords": ["the","and","for","that","with","this","from","have","were","which","would","their","there","about","into","upon","been","them","they","then","than","when","what","your","will","shall","could","should","might","must","more","most","very","some","such","each","much","many","only","also","again","still","where","while","whose","being","because","through","these","those","under","over","between","after","before","every","never","always","among","although","however","without","within","off","out","our","his","her","him","she","he","it","its","you","we","us","was","had","has","did","does","but","not","are","all","any","can","may","said","say","who","how","let","yet","nor","my","me","i","a","an","of","to","in","on","at","by","as","or","if","is","be","do","now","just","so","no","up","down","here","too","got","get","well","way"],
  "vague_words": [15-25 generic low-information words],
  "development_markers": [8-20 text-specific action or claim phrases, lowercase],
  "major_development_groups": [
    {"label": "text-specific short label", "phrases": ["text-specific phrase", "..."]}
  ],
  "anti_summary_markers": {
    "minor_dialogue": ["..."],
    "routine_actions": ["..."],
    "transitional_filler": ["..."],
    "minor_reactions": ["..."]
  },
  "secondary_focus_markers": ["..."],
  "blacklist_phrases": [],
  "summary_preferences": {
    "prefer_named_subjects": true,
    "prefer_concrete_actions_or_claims": true,
    "prefer_outcomes_or_turning_points": true,
    "avoid_dialogue_heavy_sentences": true,
    "avoid_pronoun_only_openings": true,
    "avoid_minor_reactions": true,
    "avoid_pure_description": true
  },
  "penalty_weights": { "dialogue_sprawl":4.5,"specificity":4.0,"narrative_distance":2.0,"secondary_focus":2.5,"wrong_segment":12.0,"blacklist":15.0,"opening_quote":5.0,"pronoun_start":2.2,"punctuation_end":1.0,"anti_marker":2.0,"quote_ratio":4.0 },
  "scoring_weights": { "local_tfidf":0.7,"global_tfidf":0.5,"entity_bonus":1.6,"development_bonus":2.4,"major_dev_bonus":2.0,"segment_theme_bonus":1.6,"segment_dev_bonus":2.2,"outcome_bonus":1.8,"edge_position":0.4,"length_bonus_short":-2.0,"length_bonus_medium":2.0,"length_bonus_long":1.2,"length_bonus_very_long":0.4 },
  "optimization_weights": { "sentence_part":2.0,"coverage_part":0.6,"redundancy_part":-3.5,"development_coverage_part":1.8,"segment_theme_part":1.0 },
  "hyperparameters": { "k_segments":$k_segments,"top_m_per_segment":12,"n_global_terms":15,"redundancy_threshold":0.50 }
}

Rules:
- all generated phrases lowercase
- do not force a generic arc unless clearly supported
- use text-specific labels for major_development_groups
- output ONLY the JSON object

Text sample:
$sample
"""
    ollama_generate_json(prompt; model=model, ollama_url=ollama_url, num_predict=3500, temperature=0.1)
end

function generate_segment_marker_ollama(seg_text::String, seg_id::Int, k_segments::Int;
    model::String=get(ENV,"OLLAMA_MODEL","qwen2.5:3b"), ollama_url::String=get(ENV,"OLLAMA_URL","http://localhost:11434/api/generate"))
    n = ncodeunits(seg_text)
    sample = n <= 6000 ? seg_text : safe_slice(seg_text,1,3000)*"\n...\n"*safe_slice(seg_text,n-2999,n)
    prompt = """
You are generating markers for one segment of a text summarization pipeline.
Return ONLY a valid JSON object with this exact structure:
{
  "context": "One sentence explaining what this segment mainly does or what mainly happens.",
  "themes": ["4 to 8 short lowercase keywords or phrases"],
  "development_markers": ["3 to 8 concrete lowercase action/claim phrases"],
  "anti_markers": ["0 to 6 lowercase phrases that signal low-summary-value material in this segment"]
}
Rules:
- be specific to THIS segment only
- prefer concrete developments over emotions or scenery
- output ONLY the JSON object

Segment $seg_id of $k_segments:
$sample
"""
    ollama_generate_json(prompt; model=model, ollama_url=ollama_url, num_predict=1200, temperature=0.1, readtimeout=120)
end

function build_auto_marker_raw(text::String, k_segments::Int;
    model::String=get(ENV,"OLLAMA_MODEL","qwen2.5:3b"), ollama_url::String=get(ENV,"OLLAMA_URL","http://localhost:11434/api/generate"))
    segments   = split_into_segments(text, k_segments)
    global_raw = generate_global_markers_ollama(text, k_segments; model=model, ollama_url=ollama_url)
    segment_data = Dict{String,Any}()
    for (i,seg) in enumerate(segments)
        seg_raw = try generate_segment_marker_ollama(seg, i, k_segments; model=model, ollama_url=ollama_url)
                  catch e; @warn "Segment $i marker generation failed; using fallback" exception=e
                      Dict("context"=>"Segment $i of the text","themes"=>String[],"development_markers"=>String[],"anti_markers"=>String[])
                  end
        segment_data[string(i)] = seg_raw
    end
    out = Dict{String,Any}()
    out["metadata"]               = get(global_raw, :metadata, Dict("text"=>"uploaded_text","segments"=>k_segments))
    out["characters"]             = get(global_raw, :characters, Dict("main_entities"=>String[],"all_named_entities"=>String[]))
    out["stopwords"]              = get(global_raw, :stopwords, String[])
    out["vague_words"]            = get(global_raw, :vague_words, String[])
    out["development_markers"]    = get(global_raw, :development_markers, String[])
    out["major_development_groups"] = get(global_raw, :major_development_groups, Any[])
    out["anti_summary_markers"]   = get(global_raw, :anti_summary_markers, Dict{String,Any}())
    out["secondary_focus_markers"]= get(global_raw, :secondary_focus_markers, String[])
    out["blacklist_phrases"]      = get(global_raw, :blacklist_phrases, String[])
    out["summary_preferences"]    = get(global_raw, :summary_preferences, Dict{String,Any}())
    out["penalty_weights"]        = get(global_raw, :penalty_weights, Dict{String,Any}())
    out["scoring_weights"]        = get(global_raw, :scoring_weights, Dict{String,Any}())
    out["optimization_weights"]   = get(global_raw, :optimization_weights, Dict{String,Any}())
    out["hyperparameters"]        = get(global_raw, :hyperparameters, Dict("k_segments"=>k_segments,"top_m_per_segment"=>12,"n_global_terms"=>15,"redundancy_threshold"=>0.50))
    out["segment_data"]           = segment_data
    out
end

function quote_ratio(s::AbstractString)
    total=max(length(s),1); q=count(c->c=='"'||c=='\u201c'||c=='\u201d'||c=='\'',s); q/total
end
starts_with_pronoun(s) = occursin(r"^(he|she|it|they|his|her|their|him|them|this|that|these|those)\b"i, strip(s))
has_named_entity_upload(s, m) = any(e->occursin(e,lowercase(String(s))), m.named_entities)
contains_any_phrase(sl, phrases) = any(p->!isempty(p)&&occursin(p,sl), phrases)

function candidate_hard_reject(s, m)
    ss = strip(s); isempty(ss) && return true; is_header_like(ss) && return true
    (startswith(ss,'"') || startswith(ss,'\u201c')) && return true
    quote_ratio(ss) > 0.25 && return true
    length(collect(eachmatch(r"\"[^\"]+\"", ss))) >= 3 && return true
    m.summary_preferences.avoid_pronoun_only_openings && starts_with_pronoun(ss) && !has_named_entity_upload(ss,m) && return true
    false
end

function upload_entity_bonus(s, m)
    sl=lowercase(String(s)); hits=count(e->occursin(e,sl), m.named_entities)
    hits==0 && return 0.0; min(hits,4)*m.scoring_weights.entity_bonus
end

function development_bonus(s, seg_id, m)
    sl=lowercase(String(s))
    count(p->occursin(p,sl), m.development_markers)*m.scoring_weights.development_bonus +
    count(p->occursin(p,sl), get(m.segment_dev_markers,seg_id,String[]))*m.scoring_weights.segment_dev_bonus
end

function major_dev_bonus(s, m)
    sl=lowercase(String(s)); hits=0
    for (_,phrases) in m.major_dev_groups; contains_any_phrase(sl,phrases) && (hits+=1); end
    hits*m.scoring_weights.major_dev_bonus
end

function upload_segment_theme_bonus(s, seg_id, m)
    sl=lowercase(String(s)); hits=count(w->occursin(w,sl), get(m.segment_themes,seg_id,String[]))
    min(hits,3)*m.scoring_weights.segment_theme_bonus
end

function upload_specificity_pen(s, m)
    tks=split(lowercase(String(s))); isempty(tks) && return 0.0
    ratio=count(w->w in m.vague_words, tks)/length(tks)
    ratio>0.28 ? (ratio-0.28)/0.72 : 0.0
end

function upload_narrative_dist_pen(s, seg_id, m)
    seg_id in ceil(Int,m.k_segments/3):floor(Int,2m.k_segments/3) || return 0.0
    has_named_entity_upload(String(s),m) || return m.penalty_weights.narrative_distance; 0.0
end

function upload_dialogue_sprawl_pen(s, m)
    m.summary_preferences.avoid_dialogue_heavy_sentences || return 0.0
    ss=String(s)
    nlq = length(collect(eachmatch(r"\"[^\"]+\"",ss)))+length(collect(eachmatch(r"\u201c[^\u201c\u201d]+\u201d",ss)))
    qr  = quote_ratio(ss)
    (nlq>=2 ? m.penalty_weights.dialogue_sprawl : 0.0) + (qr>0.10 ? m.penalty_weights.quote_ratio*qr : 0.0)
end

upload_opening_quote_pen(s,m)    = (startswith(strip(String(s)),'"')||startswith(strip(String(s)),'\u201c')) ? m.penalty_weights.opening_quote : 0.0
upload_wrong_seg_pen(s,seg_id,m) = contains_any_phrase(lowercase(String(s)),get(m.wrong_segment_phrases,seg_id,String[])) ? m.penalty_weights.wrong_segment : 0.0
upload_blacklist_pen(s,m)        = contains_any_phrase(lowercase(String(s)),m.blacklist_phrases) ? m.penalty_weights.blacklist : 0.0
upload_secondary_focus_pen(s,m)  = count(p->occursin(p,lowercase(String(s))),m.secondary_focus_markers)*m.penalty_weights.secondary_focus

function anti_marker_pen(s, seg_id, m)
    sl=lowercase(String(s)); hits=0
    for (_,phrases) in m.anti_summary_markers; contains_any_phrase(sl,phrases) && (hits+=1); end
    hits += count(p->occursin(p,sl), get(m.segment_anti_markers,seg_id,String[]))
    hits*m.penalty_weights.anti_marker
end

upload_pronoun_pen(s,m) = m.summary_preferences.avoid_pronoun_only_openings && starts_with_pronoun(strip(String(s))) ? m.penalty_weights.pronoun_start : 0.0

function outcome_bonus(s, m)
    sl=lowercase(String(s))
    outcome_words=["revealed","discovered","learned","escaped","destroyed","returned","concluded","attacked","won","lost","agreed","rejected","recognized","found","killed","saved","explained","showed","proved","decided"]
    count(w->occursin(w,sl), outcome_words)>0 ? m.scoring_weights.outcome_bonus : 0.0
end

function upload_sentence_score(s, seg_terms, global_terms, local_idx, n_local, seg_id, m)
    tks=tokenize(s,m.stopwords); l=length(String(s))
    length_bon = l<60 ? m.scoring_weights.length_bonus_short : l<=190 ? m.scoring_weights.length_bonus_medium :
                 l<=300 ? m.scoring_weights.length_bonus_long : m.scoring_weights.length_bonus_very_long
    edge_bon  = (local_idx==1||local_idx==n_local) ? m.scoring_weights.edge_position : 0.0
    punct_pen = occursin(r"[:;,-]$", strip(String(s))) ? m.penalty_weights.punctuation_end : 0.0

    m.scoring_weights.local_tfidf*count(w->w in seg_terms,tks) +
    m.scoring_weights.global_tfidf*count(w->w in global_terms,tks) +
    upload_entity_bonus(s,m) + development_bonus(s,seg_id,m) + major_dev_bonus(s,m) +
    upload_segment_theme_bonus(s,seg_id,m) + outcome_bonus(s,m) +
    length_bon + edge_bon -
    m.penalty_weights.specificity*upload_specificity_pen(s,m) -
    upload_pronoun_pen(s,m) - punct_pen -
    upload_narrative_dist_pen(s,seg_id,m) - upload_dialogue_sprawl_pen(s,m) -
    upload_opening_quote_pen(s,m) - upload_wrong_seg_pen(s,seg_id,m) -
    upload_blacklist_pen(s,m) - upload_secondary_focus_pen(s,m) -
    anti_marker_pen(s,seg_id,m)
end

function upload_run_ilp(shortlisted, m, K)
    n=length(shortlisted); n==0 && return Int[]

    cov_pairs   = tfidf_weights([r.sentence for r in shortlisted], m.stopwords; top_k=m.n_global_terms)
    cov_terms   = [t for (t,_) in cov_pairs]
    cov_weights = isempty(cov_pairs) ? Float64[] : [w for (_,w) in cov_pairs]./maximum([w for (_,w) in cov_pairs])

    A = zeros(Int,n,length(cov_terms))
    for i in 1:n, t in 1:length(cov_terms)
        A[i,t] = occursin(cov_terms[t], lowercase(shortlisted[i].sentence)) ? 1 : 0
    end

    tok_sets=[ Set{String}(tokenize(r.sentence,m.stopwords)) for r in shortlisted]
    pair_i=Int[];pair_j=Int[];pair_sim=Float64[]
    for i in 1:n-1, j in i+1:n
        sim=jaccard(tok_sets[i],tok_sets[j])
        sim>=m.redundancy_threshold && (push!(pair_i,i);push!(pair_j,j);push!(pair_sim,sim))
    end

    dev_group_list = collect(m.major_dev_groups)
    n_devs         = length(dev_group_list)
    dev_hit        = zeros(Int, n, n_devs)
    for i in 1:n
        sl = lowercase(shortlisted[i].sentence)
        for (k, (_, phrases)) in enumerate(dev_group_list)
            dev_hit[i, k] = contains_any_phrase(sl, phrases) ? 1 : 0
        end
    end

    theme_terms = unique(vcat([get(m.segment_themes, seg, String[]) for seg in 1:K]...))
    n_themes    = length(theme_terms)
    theme_hit   = zeros(Int, n, n_themes)
    for i in 1:n
        sl = lowercase(shortlisted[i].sentence)
        for t in 1:n_themes
            theme_hit[i, t] = occursin(theme_terms[t], sl) ? 1 : 0
        end
    end

    seg_map     = Dict(sid => [i for i in 1:n if shortlisted[i].segment == sid] for sid in 1:K)
    effective_K = min(K, count(sid -> !isempty(get(seg_map, sid, Int[])), 1:K))

    mdl = Model(HiGHS.Optimizer)
    set_silent(mdl)
    @variable(mdl, x[1:n], Bin)
    @variable(mdl, c[1:length(cov_terms)], Bin)
    @variable(mdl, y[1:length(pair_i)], Bin)
    @variable(mdl, d[1:n_devs], Bin)
    @variable(mdl, th[1:n_themes], Bin)

    for sid in 1:K
        idxs = get(seg_map, sid, Int[])
        !isempty(idxs) && @constraint(mdl, sum(x[i] for i in idxs) <= 1)
    end
    @constraint(mdl, sum(x[i] for i in 1:n) == effective_K)
    for t in 1:length(cov_terms)
        idxs = [i for i in 1:n if A[i, t] == 1]
        if isempty(idxs)
            @constraint(mdl, c[t] == 0)
        else
            @constraint(mdl, c[t] <= sum(x[i] for i in idxs))
        end
    end
    for p in 1:length(pair_i)
        i = pair_i[p]; j = pair_j[p]
        @constraint(mdl, y[p] <= x[i])
        @constraint(mdl, y[p] <= x[j])
        @constraint(mdl, y[p] >= x[i] + x[j] - 1)
    end
    for k in 1:n_devs
        idxs = [i for i in 1:n if dev_hit[i, k] == 1]
        if isempty(idxs)
            @constraint(mdl, d[k] == 0)
        else
            @constraint(mdl, d[k] <= sum(x[i] for i in idxs))
        end
    end
    for t in 1:n_themes
        idxs = [i for i in 1:n if theme_hit[i, t] == 1]
        if isempty(idxs)
            @constraint(mdl, th[t] == 0)
        else
            @constraint(mdl, th[t] <= sum(x[i] for i in idxs))
        end
    end

    sent_part  = sum(shortlisted[i].score * x[i] for i in 1:n)
    cov_part   = isempty(cov_terms) ? 0.0 : sum(cov_weights[t] * c[t] for t in 1:length(cov_terms))
    red_part   = isempty(pair_i)    ? 0.0 : sum(pair_sim[p] * y[p] for p in 1:length(pair_i))
    dev_part   = n_devs == 0        ? 0.0 : sum(d[k] for k in 1:n_devs)
    theme_part = n_themes == 0      ? 0.0 : sum(th[t] for t in 1:n_themes)

    @objective(mdl,Max, m.opt_weights.sentence_part*sent_part + m.opt_weights.coverage_part*cov_part +
               m.opt_weights.redundancy_part*red_part + m.opt_weights.development_coverage_part*dev_part +
               m.opt_weights.segment_theme_part*theme_part)
    optimize!(mdl)
    sort([i for i in 1:n if value(x[i])>0.5], by=i->shortlisted[i].segment)
end

function upload_generate_summary(extracted::Vector{String}, seg_contexts::Vector{String};
    model::String=get(ENV,"OLLAMA_MODEL","qwen2.5:3b"), ollama_url::String=get(ENV,"OLLAMA_URL","http://localhost:11434/api/generate"))
    isempty(extracted) && return String[]
    contexts=isempty(seg_contexts) ? ["Segment $i of the text" for i in 1:length(extracted)] : seg_contexts[1:min(length(seg_contexts),length(extracted))]
    context_block=join(["Passage $i: $(contexts[i])" for i in 1:length(extracted)],"\n")
    numbered=join(["$i. $s" for (i,s) in enumerate(extracted)],"\n\n")
    prompt="""
You are a summariser rewriting extracted passages into one clean sentence each.
Rules:
- exactly one sentence per numbered passage
- describe what happens or what is claimed, not the wording of the passage
- use names or explicit subjects, not vague pronouns
- no dialogue
- keep each sentence standalone and concrete

Output ONLY a numbered list from 1 to $(length(extracted)).

Background context:
$context_block

Passages:
$numbered
"""
    payload=Dict("model"=>model,"prompt"=>prompt,"stream"=>false,"options"=>Dict("temperature"=>0.2,"num_predict"=>700))
    resp=HTTP.post(ollama_url,["Content-Type"=>"application/json"],JSON3.write(payload);readtimeout=120)
    raw=strip(String(JSON3.read(String(resp.body))[:response]))
    println("\n--- RAW OLLAMA RESPONSE START ---")
    println(raw)
    println("--- RAW OLLAMA RESPONSE END ---\n")

    generated=String[]
    for line in split(raw,"\n"); m=match(r"^\d+\.\s+(.+)$",strip(line)); m!==nothing&&push!(generated,strip(m.captures[1])); end
    generated
end

function upload_run_pipeline(text::String, markers; K::Int=markers.k_segments)
    segments=split_into_segments(text,K)
    seg_sents=Dict{Int,Vector{String}}(); all_sents=String[]
    for (i,seg) in enumerate(segments)
        sents=extract_sentences(seg)
        isempty(sents)&&(sents=extract_sentences(seg;min_len=20,max_len=260))
        isempty(sents)&&begin clean=normalize_whitespace(seg); !isempty(clean)&&(sents=[clean[1:min(220,length(clean))]*(endswith(clean,".") ? "" : " .")]) end
        seg_sents[i]=sents; append!(all_sents,sents)
    end
    global_terms=Set(first.(tfidf_weights(all_sents,markers.stopwords;top_k=markers.n_global_terms)))
    candidates=NamedTuple[]
    for seg_id in 1:K
        sents=get(seg_sents,seg_id,String[])
        seg_terms=Set(first.(tfidf_weights(sents,markers.stopwords;top_k=10)))
        n_local=length(sents)
        for (idx,s) in enumerate(sents)
            candidate_hard_reject(s,markers) && continue
            sc=upload_sentence_score(s,seg_terms,global_terms,idx,n_local,seg_id,markers)
            push!(candidates,(segment=seg_id,sentence=s,score=sc,tokens=Set{String}(tokenize(s,markers.stopwords))))
        end
    end
    shortlisted=NamedTuple[]
    for seg_id in 1:K
        pool=sort(filter(r->r.segment==seg_id,candidates),by=r->-r.score)
        append!(shortlisted,pool[1:min(markers.top_m,length(pool))])
    end
    selected_ids=upload_run_ilp(shortlisted,markers,K)
    extracted=[shortlisted[i].sentence for i in selected_ids]
    seg_contexts=markers.seg_contexts[1:min(length(markers.seg_contexts),length(extracted))]
    generated=try upload_generate_summary(extracted,seg_contexts); catch e; @warn "Summary generation failed" exception=e; String[]; end
    (extracted=extracted, generated=generated)
end

# =============================================================================
# HTTP HANDLERS
# =============================================================================

function handle_summarise(req::HTTP.Request)
    headers=["Content-Type"=>"application/json","Access-Control-Allow-Origin"=>"*"]
    try
        body  =JSON3.read(String(req.body))
        source=String(get(body,:source,"upload"))
        K     =clamp(Int(get(body,:k_segments,5)),1,10)

        if source == "frankenstein"
            text_path  =joinpath(TEXTS_DIR,"frankenstein_1818.txt")
            marker_path=joinpath(MARKERS_DIR,"fstien.json")
            isfile(text_path)   || error("frankenstein_1818.txt not found")
            isfile(marker_path) || error("markers/fstien.json not found")
            text   =read(text_path,String)
            markers=fstein_load_markers(marker_path)

            if K != markers.k_segments
                markers=(k_segments=K, top_m=markers.top_m, n_global_terms=markers.n_global_terms,
                         redundancy_threshold=markers.redundancy_threshold, named_entities=markers.named_entities,
                         main_plot_chars=markers.main_plot_chars, stopwords=markers.stopwords,
                         vague_words=markers.vague_words, plot_verbs=markers.plot_verbs,
                         subplot_markers=markers.subplot_markers, creation_phrases=markers.creation_phrases,
                         murder_phrases=markers.murder_phrases, demand_phrases=markers.demand_phrases,
                         revenge_phrases=markers.revenge_phrases, death_of_phrases=markers.death_of_phrases,
                         ending_phrases=markers.ending_phrases, segment_themes=markers.segment_themes,
                         seg_contexts=markers.seg_contexts, wrong_segment_phrases=markers.wrong_segment_phrases,
                         blacklist_phrases=markers.blacklist_phrases, penalty_weights=markers.penalty_weights,
                         scoring_weights=markers.scoring_weights, opt_weights=markers.opt_weights)
            end

            result  =fstein_run_pipeline(text, markers; K=K)
            out_path=save_output("frankenstein", result.extracted, result.generated)

        elseif source == "upload"
            raw_text=String(get(body,:text,""))
            isempty(raw_text)       && error("No text provided")
            length(raw_text)<500    && error("Text too short (minimum ~500 characters)")

            auto_raw=build_auto_marker_raw(raw_text, K)
            mkpath(MARKERS_DIR)
            tmp_path=joinpath(MARKERS_DIR,"auto_generated_$(round(Int,time())).json")
            open(tmp_path,"w") do io; write(io,JSON3.write(auto_raw)); end
            markers=upload_load_markers_from_raw(auto_raw)

            if K != markers.k_segments
                markers=(k_segments=K, top_m=markers.top_m, n_global_terms=markers.n_global_terms,
                         redundancy_threshold=markers.redundancy_threshold, named_entities=markers.named_entities,
                         main_entities=markers.main_entities, stopwords=markers.stopwords,
                         vague_words=markers.vague_words, development_markers=markers.development_markers,
                         major_dev_groups=markers.major_dev_groups, seg_contexts=markers.seg_contexts,
                         segment_themes=markers.segment_themes, segment_dev_markers=markers.segment_dev_markers,
                         segment_anti_markers=markers.segment_anti_markers, anti_summary_markers=markers.anti_summary_markers,
                         secondary_focus_markers=markers.secondary_focus_markers,
                         wrong_segment_phrases=markers.wrong_segment_phrases, blacklist_phrases=markers.blacklist_phrases,
                         penalty_weights=markers.penalty_weights, scoring_weights=markers.scoring_weights,
                         opt_weights=markers.opt_weights, summary_preferences=markers.summary_preferences)
            end

            title   =try String(get(get(auto_raw,"metadata",Dict{String,Any}()),"text","uploaded_text")); catch; "uploaded_text"; end
            result  =upload_run_pipeline(raw_text, markers; K=K)
            out_path=save_output(title, result.extracted, result.generated)
        else
            error("Unknown source: $source")
        end

        return HTTP.Response(200, headers,
            JSON3.write((extracted=result.extracted, generated=result.generated, output_file=out_path, ok=true)))
    catch e
        @error "Pipeline error" exception=e
        return HTTP.Response(500, headers, JSON3.write((ok=false, error=string(e))))
    end
end

function handle_options(req::HTTP.Request)
    HTTP.Response(200,["Access-Control-Allow-Origin"=>"*","Access-Control-Allow-Methods"=>"POST, GET, OPTIONS","Access-Control-Allow-Headers"=>"Content-Type"])
end

function handle_static(req::HTTP.Request)
    path=req.target=="/" ? "/index.html" : req.target
    full=joinpath(PUBLIC_DIR,lstrip(path,'/'))
    isfile(full)||return HTTP.Response(404,"Not found")
    mime=endswith(full,".html") ? "text/html" : endswith(full,".css") ? "text/css" : endswith(full,".js") ? "application/javascript" : "application/octet-stream"
    HTTP.Response(200,["Content-Type"=>mime],read(full))
end

function router(req::HTTP.Request)
    req.method=="OPTIONS"&&return handle_options(req)
    req.method=="POST"&&req.target=="/summarise"&&return handle_summarise(req)
    return handle_static(req)
end

const PORT=parse(Int,get(ENV,"PORT","8080"))
mkpath(OUTPUT_DIR)
@info "Starting combined summariser on http://localhost:$PORT"
@info "Frankenstein → server.jl logic | Upload → Server_not_bad.jl logic"
@info "Outputs saved to: $OUTPUT_DIR"
HTTP.serve(router,"0.0.0.0",PORT)