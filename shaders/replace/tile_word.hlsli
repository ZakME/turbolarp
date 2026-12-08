// tile_word.hlsli: the word of a 16 x 16 screen tile in the title's lists of tiles by class (table 0 +0x780's
// typed buffer), which CS_WriteRasterClassificationResults (b8f3f7979d6bbc50) writes and the tiled programs
// read (the directional shadow's traces and cascades, the RT shadows' tiled forms: the replacements that
// include this file).
//
// The console's word is x | y << 8 | class word << 16, x and y in tiles, 8 bits each: its widest scene is
// 3840 pixels, 240 tiles. A wide output over 4096 pixels (LARP_DISPLAY_WIDE, 5120x1440: 320 tiles a row, 90
// rows) has the word x | y << 9 | class word << 16 instead, x 9 bits and y 7; the class word keeps its 16
// bits. The build compiles each replacement that includes this file a second time with LARP_WIDE_TILES into
// shader-replace/wide-tiles/, which the layer loads in such a run, and the translator changes the console
// programs that make and read the word the same way (crates/larp-shader/src/wide_tiles.rs).
#ifndef TILE_WORD_HLSLI
#define TILE_WORD_HLSLI

#ifdef LARP_WIDE_TILES
#define TILE_WORD_X(w) ((w) & 0x1ffu)
#define TILE_WORD_Y(w) (((w) >> 9u) & 0x7fu)
#define TILE_WORD_XY(x, y) ((x) | ((y) << 9u))
#else
#define TILE_WORD_X(w) ((w) & 0xffu)
#define TILE_WORD_Y(w) (((w) >> 8u) & 0xffu)
#define TILE_WORD_XY(x, y) ((x) | ((y) << 8u))
#endif

#endif
