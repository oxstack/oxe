# Generate just the interval entry from this checkout. Compare the shipped
# pair of ADDVs + ZIP with an integer pairwise tree and vary the hint alone.
src=crates/kernels-sys/csrc
for hint in pldl1keep pldl1strm pldl2keep; do
    sed -n '1,/OXE_FUNC_END(oxe_plane_interval)/p' "$src/oxe_plane_head_asm.S" |
        sed -e "s/oxe_plane_interval/lab_$hint/g" -e "s/pldl1keep/$hint/g" \
            -e 's/addv s3, v6.4s/addp v3.4s, v6.4s, v4.4s/' \
            -e 's/addv s4, v4.4s/addp v3.4s, v3.4s, v3.4s/' \
            -e '/zip1 v3.2s/d' > "$d/$hint.S"
    echo '.section .note.GNU-stack,"",%progbits' >> "$d/$hint.S"
done
