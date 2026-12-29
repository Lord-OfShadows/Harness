package master

import (
	"sync"
	"time"
)

// HeartbeatInterval is how often chunk servers report to the master.
const HeartbeatInterval = 5 * time.Second

// ServerState is what the master knows about one chunk server.
type ServerState struct {
	LastSeen time.Time
	Chunks   []uint64
}

// Master tracks live chunk servers.
type Master struct {
	mu      sync.Mutex
	servers map[string]*ServerState
}

// HandleHeartbeat records that a chunk server is alive and which chunks it holds.
func (m *Master) HandleHeartbeat(server string, chunks []uint64, now time.Time) {
	m.mu.Lock()
	defer m.mu.Unlock()
	m.servers[server] = &ServerState{LastSeen: now, Chunks: chunks}
}

// DeadServers lists servers that missed three heartbeats, so their chunks can be re-replicated.
func (m *Master) DeadServers(now time.Time) []string {
	m.mu.Lock()
	defer m.mu.Unlock()
	var dead []string
	for name, state := range m.servers {
		if now.Sub(state.LastSeen) > 3*HeartbeatInterval {
			dead = append(dead, name)
		}
	}
	return dead
}
