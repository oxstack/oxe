// Use the SDK's socket layouts directly. Never send a child token to an
// unrelated listener that raced the local server to its assigned port.
#include <libproc.h>
#include <netinet/in.h>
#include <stdbool.h>
#include <stdlib.h>
#include <sys/proc_info.h>

bool oxe_owns_listener(int pid, uint16_t port) {
    int bytes = proc_pidinfo(pid, PROC_PIDLISTFDS, 0, NULL, 0);
    if (bytes <= 0 || bytes > (1 << 20)) return false;
    struct proc_fdinfo *fds = malloc(bytes);
    if (!fds) return false;
    int used = proc_pidinfo(pid, PROC_PIDLISTFDS, 0, fds, bytes);
    bool found = false;
    for (int i = 0; used <= bytes && i < used / (int)sizeof(*fds); ++i) {
        if (fds[i].proc_fdtype != PROX_FDTYPE_SOCKET) continue;
        struct socket_fdinfo sock;
        if (proc_pidfdinfo(pid, fds[i].proc_fd, PROC_PIDFDSOCKETINFO,
                           &sock, sizeof(sock)) != sizeof(sock)) continue;
        const struct tcp_sockinfo *tcp = &sock.psi.soi_proto.pri_tcp;
        if (sock.psi.soi_family == AF_INET && sock.psi.soi_kind == SOCKINFO_TCP &&
            tcp->tcpsi_state == TSI_S_LISTEN && tcp->tcpsi_ini.insi_lport == htons(port) &&
            tcp->tcpsi_ini.insi_laddr.ina_46.i46a_addr4.s_addr == htonl(INADDR_LOOPBACK)) {
            found = true;
            break;
        }
    }
    free(fds);
    return found;
}
