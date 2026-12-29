package chunkserver

import (
	"errors"
	"hash/crc32"
)

// ErrCorrupt means a chunk's data no longer matches its checksum.
var ErrCorrupt = errors.New("chunk data does not match checksum")

// ChunkStore keeps chunk data in memory with a CRC32 checksum per chunk.
type ChunkStore struct {
	data      map[uint64][]byte
	checksums map[uint64]uint32
}

// WriteChunk stores data for a chunk handle and records its checksum.
func (s *ChunkStore) WriteChunk(handle uint64, data []byte) {
	s.data[handle] = data
	s.checksums[handle] = crc32.ChecksumIEEE(data)
}

// ReadChunk returns a chunk's data after verifying the checksum.
func (s *ChunkStore) ReadChunk(handle uint64) ([]byte, error) {
	data := s.data[handle]
	if crc32.ChecksumIEEE(data) != s.checksums[handle] {
		return nil, ErrCorrupt
	}
	return data, nil
}
