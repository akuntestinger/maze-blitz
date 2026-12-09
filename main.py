# Strategy: bidirectional bit-parallel BFS, lockstep, in two representations.
#
# Each maze row is one Python int (the open mask). Bit convention: column 0
# is the MOST-SIGNIFICANT bit, so column c is bit C-1-c; moving left is <<1,
# moving right is >>1, moving up/down is the same bit in the adjacent row.
# A whole BFS layer for a row is therefore a handful of big-int ops, and no
# per-cell Python object (tuple, dict, set of coordinates) exists anywhere in
# the hot path. Frontiers are int-lists; only rows holding frontier bits (or
# next to one) are visited each layer (active-row lists with a generation
# stamp for dedup), so open space costs nothing.
#
# When the frontier grows wide (active rows > 12), the search switches to a
# whole-grid representation: one Python int for the entire maze, each row
# occupying C+1 bits with a guard bit between rows so shifts never wrap
# across a row edge. One layer is then ~10 big-int ops no matter how wide
# the frontier is, which beats per-row work once the frontier covers more
# than a handful of rows. Narrow corridors never switch and stay row-based,
# where a layer costs only a few row-ops. The switch is safe mid-search:
# both representations run exact BFS layers, and the meeting rule below
# only needs each side's frontier at each depth to be exact.
#
# Meeting rule (correctness-critical): lockstep, S expands first, one layer
# per side per round. After expanding S to depth dS, the new frontier is
# checked against E's CURRENT FRONTIER ONLY; a hit means answer dS + dE.
# Then E expands the same way against S's frontier. Checking against the
# opposite side's visited set would over-report odd-length paths, and
# expanding the smaller frontier first would break the lockstep invariant,
# so neither is done. The first hit in increasing dS + dE order is the true
# shortest path. If either side's next frontier is empty, E is unreachable.
#
# I/O contract: reads /input/<id>.in (the only file in /input), writes the
# answers, one per maze, to /output/<id>.out. Standard input/output are not
# used. Standard library only (sys, os are imported; only os is needed).
import os

# '.' 'S' 'E' are open (1), '#' is a wall (0).
_TABLE = bytes.maketrans(b'.SE#', b'1110')

# Switch to the whole-grid representation once a layer's next active set
# holds more rows than this. A flat layer costs ~10 big-int ops; a row
# layer costs ~1 big-int op per active row, so the flat form wins once the
# frontier spans more than a handful of rows.
_SWITCH_ROWS = 12


def _to_flat(ints, R, W):
    """Convert a padded row-int list to one flat int.

    Row r (padded index) occupies bits [(R-r)*W, (R-r)*W + C); bit C-1-c
    of the row int lands on flat bit (R-r)*W + (C-1-c), and the guard bit
    at offset C of each row block stays 0, so a <<1/>>1 shift can never
    carry a frontier bit across a row edge into a live cell.
    """
    flat = 0
    for r in range(1, R + 1):
        x = ints[r]
        if x:
            flat |= x << ((R - r) * W)
    return flat


def _solve_flat(fs, fe, visited_s, visited_e, open_rows, R, C, ds, de):
    """Continue a bidirectional search in the whole-grid representation.

    fs/fe/visited_s/visited_e are padded row-int lists, ds/de the depths
    already reached. Returns the fewest steps, or -1 if unreachable.
    """
    W = C + 1
    open_flat = _to_flat(open_rows, R, W)
    f_s = _to_flat(fs, R, W)
    f_e = _to_flat(fe, R, W)
    # rem_* = open cells not yet visited by that side; the new frontier is
    # always a subset of rem, so rem ^= nf removes exactly the new cells.
    rem_s = open_flat & ~_to_flat(visited_s, R, W)
    rem_e = open_flat & ~_to_flat(visited_e, R, W)
    while True:
        ds += 1
        nf = ((f_s << 1) | (f_s >> 1) | (f_s << W) | (f_s >> W)) & rem_s
        if nf:
            if nf & f_e:
                return ds + de
            rem_s ^= nf
            f_s = nf
        else:
            return -1
        de += 1
        nf = ((f_e << 1) | (f_e >> 1) | (f_e << W) | (f_e >> W)) & rem_e
        if nf:
            if nf & f_s:
                return ds + de
            rem_e ^= nf
            f_e = nf
        else:
            return -1


def _solve_one(lines, i, R, C):
    """Solve one maze. lines[i:i+R] are its rows (bytes).

    Returns (answer, next_i). Answer is the fewest 4-directional steps
    from S to E, or -1 if E cannot be reached.
    """
    # Padded row lists: index 0 and R+1 are zero pad rows, so neighbour-row
    # access never needs a bounds check. Real row r (0-based) is index r+1.
    open_rows = [0] * (R + 2)
    visited_s = [0] * (R + 2)
    visited_e = [0] * (R + 2)
    fs = [0] * (R + 2)
    fe = [0] * (R + 2)
    sr = sc = er = ec = 0
    for r in range(1, R + 1):
        row = lines[i]
        i += 1
        open_rows[r] = int(row.translate(_TABLE), 2)
        j = row.find(b'S')
        if j >= 0:
            sr = r
            sc = j
        j = row.find(b'E')
        if j >= 0:
            er = r
            ec = j
    sbit = 1 << (C - 1 - sc)
    ebit = 1 << (C - 1 - ec)
    fs[sr] = sbit
    fe[er] = ebit
    visited_s[sr] = sbit
    visited_e[er] = ebit
    # Active rows for a layer must hold frontier bits OR sit next to a row
    # that does: expanding row r reads the frontier of rows r-1, r, r+1, so
    # a frontier bit in row r can seed new bits in rows r-1 and r+1 too.
    # (Starting from just [sr] would never let the search leave its row.)
    # Active rows live in plain lists; a per-side generation stamp array
    # dedupes the r-1/r/r+1 inserts without any set (set.add dominated the
    # profile). One shared generation counter, bumped per layer expansion.
    # The next-frontier lists are two ping-pong buffers per side instead of
    # a fresh [0]*(R+2) per layer: after a layer, the old frontier list is
    # retired by zeroing exactly the rows it had written (w_s/w_e), so the
    # spare is all-zero again when it is reused two layers later.
    stamp_s = [0] * (R + 2)
    stamp_e = [0] * (R + 2)
    spare_s = [0] * (R + 2)
    spare_e = [0] * (R + 2)
    w_s = [sr]
    w_e = [er]
    active_s = [r for r in (sr - 1, sr, sr + 1) if 1 <= r <= R]
    active_e = [r for r in (er - 1, er, er + 1) if 1 <= r <= R]
    gen = 0
    ds = 0
    de = 0
    while True:
        # Expand S one layer.
        ds += 1
        gen += 1
        nfs = spare_s
        nxt = []
        w = []
        for r in active_s:
            f = fs[r]
            nf = ((f << 1) | (f >> 1) | fs[r - 1] | fs[r + 1]) \
                & open_rows[r] & ~visited_s[r]
            if nf:
                if nf & fe[r]:
                    return ds + de, i
                visited_s[r] |= nf
                nfs[r] = nf
                w.append(r)
                if r > 1 and stamp_s[r - 1] != gen:
                    stamp_s[r - 1] = gen
                    nxt.append(r - 1)
                if stamp_s[r] != gen:
                    stamp_s[r] = gen
                    nxt.append(r)
                if r < R and stamp_s[r + 1] != gen:
                    stamp_s[r + 1] = gen
                    nxt.append(r + 1)
        if not nxt:
            return -1, i
        for r in w_s:
            fs[r] = 0
        spare_s = fs
        fs = nfs
        w_s = w
        active_s = nxt
        if len(nxt) > _SWITCH_ROWS:
            return _solve_flat(fs, fe, visited_s, visited_e,
                               open_rows, R, C, ds, de), i
        # Expand E one layer.
        de += 1
        gen += 1
        nfe = spare_e
        nxt = []
        w = []
        for r in active_e:
            f = fe[r]
            nf = ((f << 1) | (f >> 1) | fe[r - 1] | fe[r + 1]) \
                & open_rows[r] & ~visited_e[r]
            if nf:
                if nf & fs[r]:
                    return ds + de, i
                visited_e[r] |= nf
                nfe[r] = nf
                w.append(r)
                if r > 1 and stamp_e[r - 1] != gen:
                    stamp_e[r - 1] = gen
                    nxt.append(r - 1)
                if stamp_e[r] != gen:
                    stamp_e[r] = gen
                    nxt.append(r)
                if r < R and stamp_e[r + 1] != gen:
                    stamp_e[r + 1] = gen
                    nxt.append(r + 1)
        if not nxt:
            return -1, i
        for r in w_e:
            fe[r] = 0
        spare_e = fe
        fe = nfe
        w_e = w
        active_e = nxt
        if len(nxt) > _SWITCH_ROWS:
            return _solve_flat(fs, fe, visited_s, visited_e,
                               open_rows, R, C, ds, de), i


def main():
    name = None
    for n in os.listdir('/input'):
        if n.endswith('.in'):
            name = n
            break
    with open('/input/' + name, 'rb') as f:
        data = f.read()
    lines = data.split(b'\n')
    t = int(lines[0])
    i = 1
    out = []
    for _ in range(t):
        rc = lines[i].split()
        i += 1
        ans, i = _solve_one(lines, i, int(rc[0]), int(rc[1]))
        out.append(str(ans))
    os.makedirs('/output', exist_ok=True)
    with open('/output/' + name[:-3] + '.out', 'wb') as f:
        f.write(('\n'.join(out) + '\n').encode())


if __name__ == '__main__':
    main()
