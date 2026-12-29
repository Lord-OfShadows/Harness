package master

import "time"

// LeaseDuration is how long a primary holds a lease before it must renew it.
const LeaseDuration = 60 * time.Second

// Lease gives one chunk server the right to order mutations on a chunk.
type Lease struct {
	Primary string
	Expires time.Time
}

// GrantLease makes server the primary for a chunk until LeaseDuration from now.
func GrantLease(server string, now time.Time) *Lease {
	return &Lease{Primary: server, Expires: now.Add(LeaseDuration)}
}

// Renew extends the lease if the primary asks before it expires.
func (l *Lease) Renew(now time.Time) bool {
	if l.Expired(now) {
		return false
	}
	l.Expires = now.Add(LeaseDuration)
	return true
}

// Expired reports whether the lease can be given to another server.
func (l *Lease) Expired(now time.Time) bool {
	return !now.Before(l.Expires)
}
