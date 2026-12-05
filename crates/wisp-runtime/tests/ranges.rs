use wisp_runtime::Interp;

fn run(src: &str) -> Result<(), wisp_syntax::Diag> {
    let program = wisp_syntax::parse(src)?;
    let mut interp = Interp::new("ranges.wisp", src);
    interp.echo = false;
    interp.run(&program).map(|_| ())
}

#[test]
fn stepped_range_vectors_and_indexing_match_by_spelling() {
    run(r#"
assert(isequal(0..2..6, [0 2 4 6]));
assert(isequal(5..-2..0, [5 3 1]));
assert(isequal(0..0.25..1, [0 0.25 0.5 0.75 1]));
assert(isequal(1..-0.25..0, [1 0.75 0.5 0.25 0]));
assert(isequal(-2..2..2, [-2 0 2]));
assert(isequal(5..-2..0, 5..0 by -2));
assert(isequal(1..3, [1 2 3]));
x = [10 20 30 40 50];
assert(isequal(x[4..-2..0], [50 30 10]));
x[4..-2..0] = [5 3 1];
assert(isequal(x, [1 20 3 40 5]));
assert(isequal([0..2..4 9], [0 2 4 9]));
"#)
    .unwrap();
}

#[test]
fn descending_loop_matches_requested_backtracking_syntax() {
    run(r#"
T=4; labels=zeros(T,1); seq=[10 20 30 40]; back=zeros(T,T); j=3;
back[3,3]=2; back[2,2]=1; back[1,1]=0;
for t=T-1..-1..0
    labels[t]=seq[j]; j=back[t,j];
end
assert(isequal(labels,[10;20;30;40]));
"#)
    .unwrap();
}

#[test]
fn wrong_direction_is_empty_and_equal_endpoints_are_singletons() {
    run(r#"
assert(isempty(0..-1..3));
assert(isempty(3..1..0));
assert(isempty(3..0));
assert(isequal(2..-1..2,[2]));
assert(isequal(2..1..2,[2]));
n=0;
for t=0..-1..3, n+=1; end
for t=3..1..0, n+=1; end
assert(n==0);
"#)
    .unwrap();
}

#[test]
fn zero_step_and_nonscalar_operands_are_rejected() {
    for src in [
        "x=1..0..3;",
        "for t=3..0..0, x=t; end",
        "x=1..[1 2]..3;",
        "x=[1 2]..1..3;",
    ] {
        assert_eq!(run(src).err().unwrap().code, "E-SHAPE", "{src}");
    }
}
